"""Hybrid retrieval: uv run python rrf_search.py "your question".

Retrieve BM25 and vector candidates, then combine RANKS, not their raw scores:
    RRF(document) = sum(1 / (rank_constant + rank_in_each_list))

Ranks start at 1; an absent document contributes zero for that retriever. A row
found by both gets two contributions. Everything runs locally and reads the DB.
"""
from __future__ import annotations

import time

SCRIPT_STARTED = time.perf_counter()

import argparse
import getpass
import json
import os
from pathlib import Path
import sys
import textwrap

from stage_logging import LOG, add_logging_arguments, configure_cli_logging, run_with_total, stage

if __name__ == "__main__":
    configure_cli_logging()

with stage("rrf.import_dependencies"):
    from dotenv import load_dotenv
    import psycopg
    from psycopg.rows import dict_row
    from pgvector.psycopg import register_vector
    # Reuse the already-tested model/cache, query instruction, and vector SQL.
    from semantic_search import load_query_model, query_vector, search as vector_search, stored_model_identity


def bm25_search(conn, query, model_name, revision, candidates=50, book=None, chapter=None,
                *, source_file=None, dataset_sha256=None, book_number=None, section_number=None, authors=None):
    """Rank the same eligible corpus as the vector retriever.

    match() tokenizes ordinary language instead of interpreting punctuation as a
    search-query program. conjunction_mode=false permits any matching query term.
    Book/chapter filters and model/revision restrictions apply to both retrievers.
    """
    conditions = [
        "embedding_text @@@ paradedb.match('embedding_text', %s, conjunction_mode => false)",
        "embedding_model = %s", "embedding_revision = %s",
    ]
    parameters = [query, model_name, revision]
    if authors:
        conditions.append("source_file IN (SELECT source_file FROM inner_insights.collections WHERE author = ANY(%s))")
        parameters.append(authors)
    if book:
        conditions.append("strpos(lower(coalesce(metadata->>'book_title', '')), lower(%s)) > 0")
        parameters.append(book)
    if chapter is not None:
        conditions.append("metadata->>'chapter_number' = %s")
        parameters.append(str(chapter))
    for column, value in (("source_file", source_file), ("dataset_sha256", dataset_sha256)):
        if value is not None:
            conditions.append(column + " = %s")
            parameters.append(value)
    for key, value in (("book_number", book_number), ("section_number", section_number)):
        if value is not None:
            conditions.append("metadata->>'" + key + "' = %s")
            parameters.append(str(value))
    parameters.append(candidates)
    sql = """
        SELECT id, source_file, chunk_number, page_start, page_end, content, metadata,
               paradedb.score(id) AS bm25_score
        FROM public.book_chunks WHERE """ + " AND ".join(conditions) + """
        ORDER BY paradedb.score(id) DESC
        LIMIT %s
    """
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(sql, parameters).fetchall()


def reciprocal_rank_fusion(vector_hits, bm25_hits, rank_constant=60, top_k=5):
    """Return unique rows sorted by equally weighted reciprocal rank fusion.

    Raw cosine/BM25 scores are retained for inspection but never added together.
    Duplicates within one list contribute once and don't consume another rank.
    Ties use best individual rank, then row ID, for deterministic output.
    """
    if rank_constant < 0 or top_k < 1:
        raise ValueError("Rank constant must be nonnegative and top_k must be positive")
    merged = {}
    for retriever, hits in (("vector", vector_hits), ("bm25", bm25_hits)):
        seen, rank = set(), 0
        for hit in hits:
            row_id = hit["id"]
            if row_id in seen:
                continue
            seen.add(row_id)
            rank += 1
            if row_id not in merged:
                # Copy, so fusion doesn't alter the original candidate lists.
                merged[row_id] = {
                    **hit, "rrf_score": 0.0, "vector_rank": None, "bm25_rank": None,
                    "vector_rrf": 0.0, "bm25_rrf": 0.0,
                    "cosine_similarity": None, "bm25_score": None,
                }
                merged[row_id].pop("similarity", None)
            result = merged[row_id]
            contribution = 1.0 / (rank_constant + rank)
            result[f"{retriever}_rank"] = rank
            result[f"{retriever}_rrf"] = contribution
            result["rrf_score"] += contribution
            if retriever == "vector":
                result["cosine_similarity"] = float(hit["similarity"])
            else:
                result["bm25_score"] = float(hit["bm25_score"])
    for result in merged.values():
        meta = result.get("metadata") or {}
        for key in ("book_title", "chapter_number", "chapter_title", "archive_code", "section_type"):
            result[key] = meta.get(key)
        result["matched_by"] = [name for name in ("vector", "bm25") if result[f"{name}_rank"] is not None]
    return sorted(merged.values(), key=lambda row: (
        -row["rrf_score"],
        min(rank for rank in (row["vector_rank"], row["bm25_rank"]) if rank is not None),
        row["id"],
    ))[:top_k]


def print_results(query, rows, counts, timings):
    print(f"\nQuery: {query}")
    print(f"Candidates: vector={counts['vector']}, BM25={counts['bm25']}, unique={counts['union']}")
    print(f"Lookup time: vector={timings['vector_seconds']:.3f}s, BM25={timings['bm25_seconds']:.3f}s\n")
    if not rows:
        print("No passages found for these filters.")
        return
    for number, row in enumerate(rows, 1):
        label = row.get("book_title") or row.get("section_type") or "Collection"
        if row.get("chapter_number") is not None:
            label += f" | Chapter {row['chapter_number']}"
        if row.get("chapter_title"):
            label += ": " + row["chapter_title"]
        print(f"{number}. {label}")
        print(f"   RRF: {row['rrf_score']:.6f} | vector rank: {row['vector_rank']} | BM25 rank: {row['bm25_rank']}")
        cosine = f"{row['cosine_similarity']:.4f}" if row['cosine_similarity'] is not None else "-"
        lexical = f"{row['bm25_score']:.4f}" if row['bm25_score'] is not None else "-"
        print(f"   Cosine: {cosine} | BM25: {lexical} | PDF pages: {row['page_start']}-{row['page_end']} | row ID: {row['id']}")
        for paragraph in row["content"].split("\n\n"):
            print(textwrap.fill(paragraph, width=100))
            print()
        print("-" * 100)
    print("RRF combines ranks; these scores are not probabilities. Page numbers are PDF page positions.")


def main():
    with stage("config.load_environment"):
        load_dotenv(Path(__file__).resolve().with_name(".env"), override=False, interpolate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    add_logging_arguments(parser)
    parser.add_argument("query", help="Question/phrase in quotes; BM25 treats it as ordinary text")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=50, help="Candidates fetched from EACH retriever")
    parser.add_argument("--rrf-k", type=int, default=60, help="Rank-smoothing constant, distinct from --top-k")
    parser.add_argument("--book", help="Literal case-insensitive title substring")
    parser.add_argument("--chapter", type=int)
    parser.add_argument("--exact", action="store_true", help="Force exact vector retrieval even if HNSW exists")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--host", default=os.getenv("PGHOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PGPORT", "5432")))
    parser.add_argument("--database", default=os.getenv("PGDATABASE", "inner_insights"))
    parser.add_argument("--user", default=os.getenv("PGUSER", "inner_insights"))
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("Query must not be empty")
    if not 1 <= args.top_k <= 100 or not args.top_k <= args.candidates <= 1000:
        parser.error("Use 1 <= --top-k <= 100, and --top-k <= --candidates <= 1000")
    if args.rrf_k < 0 or (args.chapter is not None and args.chapter < 1):
        parser.error("--rrf-k must be nonnegative; --chapter must be positive")
    with stage("config.resolve_credentials"):
        password = os.getenv("PGPASSWORD") or getpass.getpass("PostgreSQL password (set PGPASSWORD in .env): ")
    with stage("database.connect"):
        conn = psycopg.connect(host=args.host, port=args.port, dbname=args.database,
                              user=args.user, password=password, connect_timeout=10,
                              autocommit=True)
    with conn:
        with stage("database.configure_session"):
            conn.execute("SET default_transaction_read_only = on")
            conn.execute("SET statement_timeout = '60s'")
            register_vector(conn)
        with stage("database.read_model_identity"):
            model_name, revision = stored_model_identity(conn)
        with stage("database.check_bm25_index"):
            ready = conn.execute("""
                SELECT indisvalid AND indisready FROM pg_index
                WHERE indexrelid = to_regclass('public.book_chunks_bm25')
            """).fetchone()
            if not ready or not ready[0]:
                raise ValueError("Build the BM25 index first; see BM25_SETUP.md")
        with stage("model.prepare"):
            model = load_query_model(model_name, revision, args.device, args.allow_download)
        with stage("query.encode"):
            started = time.perf_counter()
            vector = query_vector(model, args.query)
            embedding_seconds = time.perf_counter() - started
        # Both ranked lists see one database snapshot if ingestion runs concurrently.
        # Load the model first, so startup doesn't hold this transaction open.
        with conn.transaction():
            with stage("database.open_read_snapshot"):
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            with stage("database.bm25_search"):
                started = time.perf_counter()
                bm25_hits = bm25_search(conn, args.query, model_name, revision, args.candidates,
                                       args.book, args.chapter)
                bm25_seconds = time.perf_counter() - started
            with stage("database.vector_search"):
                started = time.perf_counter()
                vector_hits = vector_search(conn, vector, model_name, revision, args.candidates,
                                            args.book, args.chapter, args.exact)
                vector_seconds = time.perf_counter() - started
    with stage("retrieval.reciprocal_rank_fusion"):
        rows = reciprocal_rank_fusion(vector_hits, bm25_hits, args.rrf_k, args.top_k)
    counts = {"vector": len(vector_hits), "bm25": len(bm25_hits),
              "union": len({row['id'] for row in vector_hits + bm25_hits})}
    timings = {"bm25_seconds": bm25_seconds, "vector_seconds": vector_seconds,
               "query_embedding_seconds": embedding_seconds}
    LOG.debug("vector_candidates=%d bm25_candidates=%d unique_candidates=%d returned=%d exact_requested=%s",
              counts["vector"], counts["bm25"], counts["union"], len(rows), args.exact)
    with stage("output.render"):
        if args.json:
            print(json.dumps({"query": args.query, "rank_constant": args.rrf_k,
                              "candidate_limit_per_retriever": args.candidates,
                              "candidate_counts": counts, "timings": timings,
                              "matches": rows}, ensure_ascii=False, indent=2))
        else:
            print_results(args.query, rows, counts, timings)


if __name__ == "__main__":
    try:
        run_with_total(main, SCRIPT_STARTED)
    except (ValueError, psycopg.Error, OSError) as error:
        raise SystemExit(f"Hybrid search failed: {error}")
