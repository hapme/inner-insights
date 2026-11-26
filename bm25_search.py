import time

SCRIPT_STARTED = time.perf_counter()

import argparse
import json
import os
from pathlib import Path

from stage_logging import LOG, add_logging_arguments, configure_cli_logging, run_with_total, stage

if __name__ == "__main__":
    configure_cli_logging()

with stage("bm25.import_dependencies"):
    from dotenv import load_dotenv
    import psycopg
    from psycopg.rows import dict_row


def main():
    with stage("config.load_environment"):
        load_dotenv(Path(__file__).resolve().with_name(".env"), override=False, interpolate=False)
    parser = argparse.ArgumentParser()
    add_logging_arguments(parser)
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if not args.query.strip() or not 1 <= args.top_k <= 100:
        parser.error("Supply a nonempty query and --top-k between 1 and 100")
    if not os.getenv("PGPASSWORD"):
        parser.error("Set PGPASSWORD in .env")
    with stage("database.connect"):
        conn = psycopg.connect(
            host=os.getenv("PGHOST", "127.0.0.1"), port=os.getenv("PGPORT", "5432"),
            dbname=os.getenv("PGDATABASE", "inner_insights"), user=os.getenv("PGUSER", "inner_insights"),
            password=os.environ["PGPASSWORD"], row_factory=dict_row,
        )
    with conn:
        with stage("database.configure_session"):
            conn.execute("SET TRANSACTION READ ONLY")
        with stage("database.bm25_search"):
            rows = conn.execute("""
                SELECT id, chunk_number, source_file, page_start, page_end, content,
                       metadata, paradedb.score(id) AS bm25_score
                FROM public.book_chunks
                WHERE embedding_text @@@ %s
                ORDER BY paradedb.score(id) DESC
                LIMIT %s
            """, (args.query, args.top_k)).fetchall()
        LOG.debug("bm25_matches=%d", len(rows))
    with stage("output.render"):
        if args.json:
            print(json.dumps({"query": args.query, "matches": rows}, ensure_ascii=False, indent=2))
        elif not rows:
            print("No matching passages found.")
        else:
            for rank, row in enumerate(rows, 1):
                meta = row["metadata"] or {}
                print(f"\n{rank}. BM25 {row['bm25_score']:.4f} | row ID {row['id']}")
                print(f"{meta.get('book_title')} | Chapter {meta.get('chapter_number')}: "
                      f"{meta.get('chapter_title')}")
                print(f"PDF pages {row['page_start']}-{row['page_end']}")
                print(row["content"])


if __name__ == "__main__":
    run_with_total(main, SCRIPT_STARTED)
