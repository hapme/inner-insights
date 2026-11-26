"""Embed document chunks locally on the GPU and commit resumable PostgreSQL batches.

Run --init-db once, then --limit 1000 for a benchmark; omit --limit for the full file.
Downloading model weights requires internet, but the passage text stays on this PC.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import getpass
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import time

import numpy as np
import psycopg
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector
from dotenv import load_dotenv


MODEL = "BAAI/bge-base-en-v1.5"
DIMENSIONS = 768
INPUT = Path("output/chunks-all-smart.jsonl")
# This key allows only one copy of this ingestion script to write at a time.
# PostgreSQL releases the session-level advisory lock when the connection closes.
LOCK_KEY = 648230119

SCHEMA_SQL = """
ALTER TABLE book_chunks
    ADD COLUMN IF NOT EXISTS embedding_text text,
    ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS dataset_sha256 text,
    ADD COLUMN IF NOT EXISTS embedding_input_sha256 text,
    ADD COLUMN IF NOT EXISTS embedding_revision text,
    ADD COLUMN IF NOT EXISTS embedding_precision text;
"""

INSERT_SQL = """
INSERT INTO book_chunks (
    source_file, page_start, page_end, chunk_number, content,
    embedding_model, embedding, embedding_text, metadata, dataset_sha256,
    embedding_input_sha256, embedding_revision, embedding_precision
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


@dataclass(frozen=True)
class RunIdentity:
    """A chunk may be skipped only if it belongs to the same embedding run."""
    dataset_sha256: str
    model: str
    revision: str
    precision: str


def file_sha256(path):
    """Fingerprint the file without reading its roughly 500 MB into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_sha256(chunk):
    return hashlib.sha256(chunk["embedding_text"].encode("utf-8")).hexdigest()


def read_chunks(path, limit=None):
    """Yield one validated record at a time; --limit refers to input positions.

    Repeating --limit 1000 checks those same first 1000 records, not 1000 new ones.
    The full-file command checks the whole file and skips committed benchmark rows.
    """
    with path.open(encoding="utf-8") as source:
        lines = source if limit is None else islice(source, limit)
        previous = None
        source_file = None
        for line_number, line in enumerate(lines, 1):
            chunk = json.loads(line)
            for key in ("source_file", "content", "embedding_text"):
                if not isinstance(chunk.get(key), str) or not chunk[key].strip():
                    raise ValueError(f"Missing {key} in input line {line_number}")
            for key in ("chunk_number", "page_start", "page_end"):
                if type(chunk.get(key)) is not int:
                    raise ValueError(f"Invalid {key} in input line {line_number}")
            if chunk["chunk_number"] < 0 or not 1 <= chunk["page_start"] <= chunk["page_end"]:
                raise ValueError(f"Invalid number/page range in line {line_number}")
            if previous is not None and chunk["chunk_number"] <= previous:
                raise ValueError("Input chunk numbers must increase without duplicates")
            previous = chunk["chunk_number"]
            if source_file is not None and chunk["source_file"] != source_file:
                raise ValueError("Use a separate run for each source document")
            source_file = chunk["source_file"]
            yield chunk


def batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def check_database(conn, require_ingestion_columns=True):
    """Fail before downloading a model if vector dimensions/schema are wrong."""
    mismatch = conn.execute("""
        SELECT datcollversion, pg_database_collation_actual_version(oid)
        FROM pg_database WHERE datname = current_database()
    """).fetchone()
    if mismatch[0] != mismatch[1]:
        raise ValueError("Fix the database collation mismatch before ingestion")
    columns = dict(conn.execute("""
        SELECT attname, format_type(atttypid, atttypmod)
        FROM pg_attribute
        WHERE attrelid = to_regclass('book_chunks') AND attnum > 0 AND NOT attisdropped
    """).fetchall())
    if columns.get("embedding") != f"vector({DIMENSIONS})":
        raise ValueError(f"book_chunks.embedding must be vector({DIMENSIONS})")
    required = {"embedding_text", "metadata", "dataset_sha256", "embedding_input_sha256",
                "embedding_revision", "embedding_precision"}
    if require_ingestion_columns and not required.issubset(columns):
        raise ValueError("Run: uv run python ingest_embeddings.py --init-db")
    conn.commit()


def pending_chunks(conn, batch, identity):
    """Skip identical saved rows; never overwrite an incompatible existing row.

    The original table already has UNIQUE(source_file, chunk_number). A conflict
    from a changed file/model is an error, not permission to mix embedding spaces.
    """
    existing = {
        row[0]: row[1:]
        for row in conn.execute("""
            SELECT chunk_number, dataset_sha256, embedding_input_sha256,
                   embedding_model, embedding_revision, embedding_precision
            FROM book_chunks WHERE source_file = %s AND chunk_number = ANY(%s)
        """, (batch[0]["source_file"], [c["chunk_number"] for c in batch])).fetchall()
    }
    pending = []
    for chunk in batch:
        saved = existing.get(chunk["chunk_number"])
        expected = (identity.dataset_sha256, input_sha256(chunk), identity.model,
                    identity.revision, identity.precision)
        if saved is None:
            pending.append(chunk)
        elif tuple(saved) != expected:
            raise ValueError(
                f"Existing chunk {chunk['chunk_number']} uses a different input/model. "
                "No row was overwritten. Use a separate table for another dataset/model.")
    # End the read transaction before GPU work; batch inserts have their own commit.
    conn.commit()
    return pending


def save_batch(conn, chunks, vectors, identity):
    """A batch is all-or-nothing; an interrupted batch is simply retried next run."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(chunks), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError("Unexpected/non-finite embeddings; batch not saved")
    # Store unit-length float32 vectors. GPU fp16 output can have small norm errors.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero-length embedding; batch not saved")
    vectors = vectors / norms
    rows = []
    for chunk, vector in zip(chunks, vectors):
        metadata = {k: v for k, v in chunk.items() if k not in ("content", "embedding_text")}
        rows.append((
            chunk["source_file"], chunk["page_start"], chunk["page_end"],
            chunk["chunk_number"], chunk["content"], identity.model, vector,
            chunk["embedding_text"], Jsonb(metadata), identity.dataset_sha256,
            input_sha256(chunk), identity.revision, identity.precision))
    with conn.transaction():
        with conn.cursor() as cursor:
            cursor.executemany(INSERT_SQL, rows)


def load_model(revision=None):
    """Resolve an immutable revision and load it on CUDA, using fp16 for headroom."""
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; verify GPU-enabled PyTorch first")
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer
    # Resolving a revision is a metadata request, not an upload of document text.
    revision = revision or HfApi().model_info(MODEL).sha
    print("Loading BGE Base on the GPU (model files download if not already cached)...", flush=True)
    model = SentenceTransformer(MODEL, revision=revision, device="cuda")
    if model.get_sentence_embedding_dimension() != DIMENSIONS:
        raise ValueError("Model dimensions do not match the database")
    model.half()
    print(f"GPU: {torch.cuda.get_device_name(0)}; batch inference uses fp16", flush=True)
    return model, revision


def encode(model, chunks, batch_size):
    texts = [chunk["embedding_text"] for chunk in chunks]
    # Never rely on SentenceTransformer's default truncation: check every input.
    lengths = model.tokenizer(texts, add_special_tokens=True, truncation=False,
                              return_length=True, verbose=False)["length"]
    limit = min(model.max_seq_length, 512)
    if max(lengths) > limit:
        raise ValueError(f"Embedding text exceeds the {limit}-token limit; fix chunking")
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)


def main():
    # Share connection settings with semantic_search.py and Docker Compose.
    # Shell variables take precedence over .env, and CLI options override defaults.
    load_dotenv(Path(__file__).with_name(".env"), override=False, interpolate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--init-db", action="store_true")
    parser.add_argument("--revision", help="Pinned Hugging Face model commit, e.g. from the last report")
    parser.add_argument("--host", default=os.getenv("PGHOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PGPORT", "5432")))
    parser.add_argument("--database", default=os.getenv("PGDATABASE", "inner_insights"))
    parser.add_argument("--user", default=os.getenv("PGUSER", "inner_insights"))
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    if not args.init_db and not args.input.is_file():
        parser.error(f"Chunk file not found: {args.input}")
    password = os.getenv("PGPASSWORD") or getpass.getpass("PostgreSQL password (set PGPASSWORD in .env): ")
    with psycopg.connect(host=args.host, port=args.port, dbname=args.database,
                        user=args.user, password=password, connect_timeout=10) as conn:
        if args.init_db:
            check_database(conn, require_ingestion_columns=False)
            conn.execute(SCHEMA_SQL)
            conn.commit()
            print("Ingestion columns ready; existing data preserved. No model downloaded.")
            return
        check_database(conn)
        if not conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,)).fetchone()[0]:
            raise ValueError("Another ingestion run is already active; stop it first")
        conn.commit()
        register_vector(conn)
        conn.commit()
        print("Checking input fingerprint...", flush=True)
        fingerprint = file_sha256(args.input)
        model, revision = load_model(args.revision)
        identity = RunIdentity(fingerprint, MODEL, revision, "fp16")
        # Warm up CUDA once, so model download/startup isn't counted as throughput.
        first = next(read_chunks(args.input, 1), None)
        if first is None:
            raise ValueError("Chunk file is empty")
        encode(model, [first], args.batch_size)
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        processed = inserted = skipped = 0
        embedding_seconds = database_seconds = 0.0
        started = last_progress = time.perf_counter()
        try:
            for batch in batches(read_chunks(args.input, args.limit), args.batch_size):
                tick = time.perf_counter()
                pending = pending_chunks(conn, batch, identity)
                database_seconds += time.perf_counter() - tick
                skipped += len(batch) - len(pending)
                if pending:
                    tick = time.perf_counter()
                    vectors = encode(model, pending, args.batch_size)
                    torch.cuda.synchronize()
                    embedding_seconds += time.perf_counter() - tick
                    tick = time.perf_counter()
                    save_batch(conn, pending, vectors, identity)
                    database_seconds += time.perf_counter() - tick
                    inserted += len(pending)
                processed += len(batch)
                if time.perf_counter() - last_progress >= 5:
                    elapsed = time.perf_counter() - started
                    print(f"Checked {processed:,}; saved {inserted:,}; skipped {skipped:,}; "
                          f"{elapsed:.1f}s elapsed", flush=True)
                    last_progress = time.perf_counter()
        except KeyboardInterrupt:
            print("Interrupted. Committed batches are safe; rerun the same command to resume.")
            raise SystemExit(130)
        elapsed = time.perf_counter() - started
        total = None
        chunk_report = args.input.with_suffix(".report.json")
        if chunk_report.exists():
            total = json.loads(chunk_report.read_text(encoding="utf-8")).get("chunk_count")
        # Estimate from actual embedding+DB work, not download time or skipped rows.
        work_seconds = embedding_seconds + database_seconds
        rate = inserted / work_seconds if inserted and work_seconds else None
        report = {
            "input": str(args.input), "dataset_sha256": fingerprint, "model": MODEL,
            "model_revision": revision, "precision": identity.precision,
            "dimensions": DIMENSIONS, "batch_size": args.batch_size,
            "input_limit": args.limit, "checked": processed, "inserted": inserted,
            "skipped": skipped, "elapsed_seconds": round(elapsed, 2),
            "embedding_seconds": round(embedding_seconds, 2),
            "database_seconds": round(database_seconds, 2),
            "new_chunks_per_second": round(rate, 2) if rate else None,
            "peak_gpu_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "estimated_full_run_minutes": round(total / rate / 60, 1) if total and rate else None,
        }
        output = Path("output/embedding-benchmark.json" if args.limit else "output/embedding-run.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Finished: {processed:,} checked; {inserted:,} saved; {skipped:,} already present")
        print(f"Processing time: {elapsed:.1f}s (excludes model loading/download and warmup)")
        if rate:
            print(f"Throughput: {rate:.1f} new chunks/s")
        if report["estimated_full_run_minutes"]:
            print(f"Estimated full-file processing: {report['estimated_full_run_minutes']} minutes")
        print(f"Report: {output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, psycopg.Error) as error:
        # Don't dump a connection string/password; show only a useful error.
        raise SystemExit(f"Ingestion failed: {error}")
