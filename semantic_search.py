"""Search stored embeddings: uv run python semantic_search.py "your query".

Uses the database's exact BGE revision, cached model files, and read-only queries.
No PDF parsing, document re-embedding, or model download is needed for normal use.
"""
from __future__ import annotations

import time

SCRIPT_STARTED = time.perf_counter()

import argparse
import getpass
import json
import logging
import os
from pathlib import Path
import sys
import textwrap

from stage_logging import LOG, add_logging_arguments, configure_cli_logging, run_with_total, stage

if __name__ == "__main__":
    configure_cli_logging()

with stage("semantic.import_dependencies"):
    import numpy as np
    import psycopg
    from psycopg.rows import dict_row
    from pgvector.psycopg import register_vector
    from dotenv import load_dotenv


MODEL = "BAAI/bge-base-en-v1.5"
DIMENSIONS = 768
# BGE recommends this instruction for short search queries, not for documents.
# Both sides still use the same model weights and cosine-distance vector space.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def stored_model_identity(conn):
    """Reject empty/mixed embedding spaces instead of searching them together."""
    column = conn.execute("""
        SELECT format_type(atttypid, atttypmod) FROM pg_attribute
        WHERE attrelid = to_regclass('book_chunks') AND attname = 'embedding'
          AND NOT attisdropped
    """).fetchone()
    if column is None or column[0] != f"vector({DIMENSIONS})":
        raise ValueError(f"Expected book_chunks.embedding to be vector({DIMENSIONS})")
    identities = conn.execute("""
        SELECT DISTINCT embedding_model, embedding_revision FROM book_chunks
    """).fetchall()
    if not identities:
        raise ValueError("No embeddings found; run ingestion first")
    if len(identities) != 1:
        raise ValueError("Multiple embedding models/revisions found; search one embedding space at a time")
    model_name, revision = identities[0]
    if model_name != MODEL or not revision:
        raise ValueError("This script requires the recorded BGE Base English v1.5 model revision")
    return model_name, revision


def load_query_model(model_name, revision, device="auto", allow_download=False):
    with stage("model.import_pytorch"):
        import torch
    with stage("model.import_sentence_transformers"):
        from sentence_transformers import SentenceTransformer
    with stage("model.select_device"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu or check PyTorch")
    LOG.debug("model_device=%s allow_download=%s", device, allow_download)
    # Profiling mode initializes/synchronizes CUDA explicitly to attribute its
    # otherwise lazy startup cost. Normal WARNING-level runs retain lazy startup.
    profiling = LOG.isEnabledFor(logging.INFO)
    if device == "cuda" and profiling:
        with stage("model.initialize_cuda"):
            torch.cuda.init()
            torch.cuda.synchronize()
    # SentenceTransformer loads weights and places them on the chosen device in
    # one constructor. This timer intentionally covers both disk load and transfer.
    with stage("model.load_weights_and_place_on_device"):
        model = SentenceTransformer(model_name, revision=revision, device=device,
                                    local_files_only=not allow_download)
        if device == "cuda" and profiling:
            torch.cuda.synchronize()
    # New releases renamed this method. Keep compatibility with older versions
    # without emitting the deprecation warning seen during the ingestion run.
    dimension_method = getattr(model, "get_embedding_dimension", None)
    if dimension_method is None:
        dimension_method = model.get_sentence_embedding_dimension
    if dimension_method() != DIMENSIONS:
        raise ValueError("Query model dimensions do not match the saved vectors")
    if device == "cuda":
        with stage("model.convert_to_fp16"):
            model.half()  # Match ingestion's GPU precision; store/query vectors as float32.
            if profiling:
                torch.cuda.synchronize()
    return model


def query_vector(model, query):
    """Encode only the query, refusing silent truncation of an overlong query."""
    if not query.strip():
        raise ValueError("Query must not be empty")
    text = QUERY_INSTRUCTION + query.strip()
    with stage("query.tokenize", level=logging.DEBUG):
        count = len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False))
    limit = min(model.max_seq_length, 512)
    if count > limit:
        raise ValueError(f"Query uses {count} tokens including its instruction; shorten it to fit {limit}")
    LOG.debug("query_tokens=%d token_limit=%d", count, limit)
    with stage("query.model_inference", level=logging.DEBUG):
        # convert_to_numpy copies the result to CPU, completing the GPU work.
        vector = np.asarray(model.encode(text, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
    if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all():
        raise ValueError("Query model returned an invalid embedding")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Query model returned a zero vector")
    return vector / norm


def search(conn, vector, model_name, revision, top_k=5, book=None, chapter=None, exact=False,
           *, source_file=None, dataset_sha256=None, book_number=None, section_number=None, authors=None):
    """Cosine nearest neighbors, optionally filtered by book title/chapter.

    pgvector's <=> operator is COSINE DISTANCE: smaller is closer.
    Report 1-distance as similarity; it is a ranking score, not a probability.
    Keep ORDER BY on raw distance so a future cosine HNSW index can be used.
    Every user value is passed as a SQL parameter, never inserted into SQL text.
    """
    conditions = ["embedding_model = %s", "embedding_revision = %s"]
    parameters = [vector, model_name, revision]
    if authors:
        conditions.append("source_file IN (SELECT source_file FROM inner_insights.collections WHERE author = ANY(%s))")
        parameters.append(authors)
    if book:
        # Literal case-insensitive substring: % and _ are not wildcard characters.
        conditions.append("strpos(lower(coalesce(metadata->>'book_title', '')), lower(%s)) > 0")
        parameters.append(book)
    if chapter is not None:
        conditions.append("metadata->>'chapter_number' = %s")
        parameters.append(str(chapter))
    # The web reader uses exact collection/section identities, rather than title
    # substrings. Existing command-line callers need no changes.
    for column, value in (("source_file", source_file), ("dataset_sha256", dataset_sha256)):
        if value is not None:
            conditions.append(column + " = %s")
            parameters.append(value)
    for key, value in (("book_number", book_number), ("section_number", section_number)):
        if value is not None:
            conditions.append("metadata->>'" + key + "' = %s")
            parameters.append(str(value))
    parameters.extend([vector, top_k])
    sql = """
        SELECT id, source_file, chunk_number, page_start, page_end, content, metadata,
               1 - (embedding <=> %s) AS similarity
        FROM book_chunks WHERE """ + " AND ".join(conditions) + """
        ORDER BY embedding <=> %s
        LIMIT %s
    """
    with conn.transaction():
        if exact:
            # An exact scan remains useful as a baseline if HNSW is added later.
            conn.execute("SET LOCAL enable_indexscan = off")
        else:
            # Relevant only if a future HNSW index exists; enough candidates for
            # ordinary small top-k requests. This does not create an index.
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)",
                         (str(max(100, top_k * 4)),))
            conn.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
        with conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(sql, parameters).fetchall()
    for row in rows:
        metadata = row["metadata"] or {}
        for key in ("book_title", "chapter_number", "chapter_title", "archive_code", "section_type"):
            row[key] = metadata.get(key)
        row["similarity"] = float(row["similarity"])
    return rows


def print_matches(query, rows):
    print(f"\nQuery: {query}\n")
    if not rows:
        print("No matching passages found for these filters.")
        return
    for rank, row in enumerate(rows, 1):
        title = row.get("book_title") or row.get("section_type") or "Collection"
        chapter = row.get("chapter_number")
        label = f"{title} | Chapter {chapter}" if chapter is not None else title
        if row.get("chapter_title"):
            label += ": " + row["chapter_title"]
        pages = str(row["page_start"])
        if row["page_end"] != row["page_start"]:
            pages += "-" + str(row["page_end"])
        print(f"{rank}. {label}")
        print(f"   Cosine similarity: {row['similarity']:.4f} | PDF pages: {pages} | Chunk: {row['chunk_number']}")
        for paragraph in row["content"].split("\n\n"):
            print(textwrap.fill(paragraph, width=100))
            print()
        print("-" * 100)
    print("Scores are cosine similarities, not probabilities. Page references are PDF page positions.")


def main():
    # Resolve beside this script, even if called from a different working folder.
    # Existing shell variables win; don't expand ${...} inside a literal password.
    with stage("config.load_environment"):
        load_dotenv(Path(__file__).with_name(".env"), override=False, interpolate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    add_logging_arguments(parser)
    parser.add_argument("query", help="Search question or phrase; put it in quotes")
    parser.add_argument("--top-k", type=int, default=5, help="Number of passages, default 5")
    parser.add_argument("--book", help="Case-insensitive substring of a book title")
    parser.add_argument("--chapter", type=int, help="Restrict to a chapter number")
    parser.add_argument("--json", action="store_true", help="Machine-readable JSON on stdout")
    parser.add_argument("--exact", action="store_true", help="Force an exact vector scan even if HNSW exists")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--allow-download", action="store_true", help="Permit model download if cache is missing")
    parser.add_argument("--host", default=os.getenv("PGHOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PGPORT", "5432")))
    parser.add_argument("--database", default=os.getenv("PGDATABASE", "inner_insights"))
    parser.add_argument("--user", default=os.getenv("PGUSER", "inner_insights"))
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("Query must not be empty")
    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")
    if args.chapter is not None and args.chapter < 1:
        parser.error("--chapter must be positive")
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
        with stage("model.prepare"):
            model = load_query_model(model_name, revision, args.device, args.allow_download)
        with stage("query.encode"):
            vector = query_vector(model, args.query)
        with stage("database.vector_search"):
            rows = search(conn, vector, model_name, revision, args.top_k,
                          args.book, args.chapter, args.exact)
        LOG.debug("vector_matches=%d exact_requested=%s", len(rows), args.exact)
    with stage("output.render"):
        if args.json:
            print(json.dumps({"query": args.query, "matches": rows}, ensure_ascii=False, indent=2))
        else:
            print_matches(args.query, rows)


if __name__ == "__main__":
    try:
        run_with_total(main, SCRIPT_STARTED)
    except (ValueError, psycopg.Error, OSError) as error:
        raise SystemExit(f"Search failed: {error}")
