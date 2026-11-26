"""A single warm model, a small connection pool, and database-backed reading."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import threading
import time

from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from rrf_search import bm25_search, reciprocal_rank_fusion
from semantic_search import load_query_model, query_vector, search as vector_search, stored_model_identity
from .reader import ReaderRepository, prepare_reader

LOGGER = logging.getLogger("inner_insights")
ROOT = Path(__file__).resolve().parents[1]


class NotReadyError(RuntimeError):
    pass


class BusyError(RuntimeError):
    pass


@dataclass
class Config:
    host: str
    port: int
    database: str
    user: str
    password: str = field(repr=False)
    device: str = "auto"

    @classmethod
    def from_env(cls):
        load_dotenv(ROOT / ".env", override=False, interpolate=False)
        return cls(os.getenv("PGHOST", "127.0.0.1"), int(os.getenv("PGPORT", "5432")),
                   os.getenv("PGDATABASE", "inner_insights"), os.getenv("PGUSER", "inner_insights"),
                   os.getenv("PGPASSWORD", ""), os.getenv("INNER_INSIGHTS_DEVICE", "auto"))


class Engine:
    def __init__(self, config=None):
        self.config = config or Config.from_env()
        self.pool = None
        self.repo = None
        self.model = None
        self.model_name = self.revision = None
        self.reader_ready = self.model_ready = False
        self.phase = "Starting the workspace"
        self.error = None
        self._thread = None
        self._start_lock = threading.Lock()
        self._search_lock = threading.Lock()
        self._closed = threading.Event()

    def status(self):
        return {"phase": self.phase, "reader_ready": self.reader_ready,
                "keyword_ready": self.reader_ready, "semantic_ready": self.model_ready,
                "ready": self.reader_ready and self.model_ready, "error": self.error}

    def start(self):
        with self._start_lock:
            if self._thread and self._thread.is_alive():
                return False
            if self.model_ready:
                return False
            self.error = None
            target = self._prepare_model if self.reader_ready else self._prepare_all
            self._thread = threading.Thread(target=target, daemon=True, name="inner-insights-startup")
            self._thread.start()
            return True

    def _progress(self, text):
        self.phase = text

    def _prepare_all(self):
        try:
            if not self.config.password:
                raise ValueError("PGPASSWORD is missing")
            self.phase = "Connecting to the collection"
            if self.pool:
                self.pool.close()

            def configure(conn):
                register_vector(conn)

            self.pool = ConnectionPool(
                conninfo="", kwargs={"host": self.config.host, "port": self.config.port,
                    "dbname": self.config.database, "user": self.config.user,
                    "password": self.config.password, "connect_timeout": 5, "autocommit": True},
                min_size=1, max_size=4, timeout=15, open=False, configure=configure)
            self.pool.open(wait=True, timeout=20)
            prepare_reader(self.pool, self._progress)
            self.repo = ReaderRepository(self.pool)
            with self.pool.connection() as conn:
                self.model_name, self.revision = stored_model_identity(conn)
            self.reader_ready = True
            self._prepare_model()
        except Exception:
            LOGGER.exception("Workspace preparation failed")
            self.phase = "The collection could not be opened"
            self.error = "Check that Docker and the database are running, then retry."

    def _prepare_model(self):
        try:
            self.phase = "Preparing meaning-based search"
            with self.pool.connection() as conn:
                self.model_name, self.revision = stored_model_identity(conn)
            model = load_query_model(self.model_name, self.revision, self.config.device, False)
            if self._closed.is_set():
                return
            self.phase = "Warming up the search engine"
            query_vector(model, "awareness")
            self.model = model
            self.model_ready = True
            self.phase = "Ready to explore"
            LOGGER.info("Search engine ready; model remains loaded between requests")
        except Exception:
            LOGGER.exception("Semantic model preparation failed")
            self.phase = "Reading and keyword search are ready"
            self.error = "Meaning-based search could not start. You can still read or use Keyword search."

    def close(self):
        self._closed.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self.pool:
            self.pool.close(timeout=5)
        self.model = None

    def require_reader(self):
        if not self.reader_ready:
            raise NotReadyError("The collection is still being prepared. Please try again shortly.")
        return self.repo

    def search(self, request):
        repo = self.require_reader()
        if request.mode != "keyword" and not self.model_ready:
            raise NotReadyError("Meaning-based search is preparing. Try Keyword search or wait a moment.")
        if not self._search_lock.acquire(blocking=False):
            raise BusyError("A search is already running. Please try again shortly.")
        try:
            collection = repo.collection(request.collection_id) if request.collection_id is not None else None
            if request.collection_id is not None and not collection:
                raise ValueError("Choose an available collection.")
            if request.book_number is not None and collection is None:
                raise ValueError("Choose a collection before filtering by book.")
            available_authors = {row['name'] for row in repo.authors()}
            if any(author not in available_authors for author in request.authors):
                raise ValueError("Choose authors from the available collection.")
            section_number = None
            if request.section_id is not None:
                section = repo.section_meta(request.section_id)
                if (not section or collection is None or section["collection_id"] != collection["id"]
                        or (request.book_number is not None and section["book_number"] != request.book_number)):
                    raise ValueError("Choose a chapter from the selected collection and book.")
                section_number = section["source_section_number"]
            filters = {"source_file": collection["source_file"] if collection else None,
                       "dataset_sha256": collection["dataset_sha256"] if collection else None,
                       "book_number": request.book_number, "section_number": section_number,
                       "authors": list(dict.fromkeys(request.authors))}
            candidates = min(500, max(50, request.top_k * 5))
            vector_hits, lexical_hits, timings = [], [], {}
            total_started = time.perf_counter()
            vector = None
            if request.mode != "keyword":
                started = time.perf_counter()
                vector = query_vector(self.model, request.query)
                timings["encoding_ms"] = round((time.perf_counter() - started) * 1000, 1)
            with self.pool.connection() as conn, conn.transaction():
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                conn.execute("SET LOCAL statement_timeout = '60s'")
                if request.mode in ("keyword", "both"):
                    started = time.perf_counter()
                    lexical_hits = bm25_search(conn, request.query, self.model_name, self.revision,
                                               candidates if request.mode == "both" else request.top_k,
                                               **filters)
                    timings["keyword_ms"] = round((time.perf_counter() - started) * 1000, 1)
                if request.mode in ("semantic", "both"):
                    started = time.perf_counter()
                    vector_hits = vector_search(conn, vector, self.model_name, self.revision,
                                                candidates if request.mode == "both" else request.top_k,
                                                **filters)
                    timings["semantic_ms"] = round((time.perf_counter() - started) * 1000, 1)
            started = time.perf_counter()
            if request.mode == "both":
                hits = reciprocal_rank_fusion(vector_hits, lexical_hits, 60, request.top_k)
            else:
                hits = lexical_hits if request.mode == "keyword" else vector_hits
            timings["fusion_ms"] = round((time.perf_counter() - started) * 1000, 1)
            locations = repo.locations([hit["id"] for hit in hits])
            details = repo.settings()["show_technical_details"]
            sources = repo.source_details()
            results = []
            for rank, hit in enumerate(hits, 1):
                meta, location = hit.get("metadata") or {}, locations.get(hit["id"])
                if not location:
                    raise NotReadyError("The reading index needs to be refreshed. Restart the workspace.")
                content = hit["content"]
                excerpt = content if len(content) <= 1100 else content[:1100].rsplit(" ", 1)[0] + "…"
                book = meta.get("book_title")
                source = sources.get(hit['source_file'], {})
                author = source.get('author') or meta.get('author')
                chapter = meta.get("chapter_title") or (f"Chapter {meta['chapter_number']}" if meta.get("chapter_number") else None)
                reference = (f"Collection pp. {hit['page_start']}–{hit['page_end']}" if meta.get('page_kind', 'pdf') == 'pdf'
                             else f"Section {meta.get('section_number', 0) + 1}")
                citation = " · ".join(str(part) for part in (author, book or source.get('title'), chapter, reference) if part)
                item = {"id": hit["id"], "rank": rank, "book_title": book, "author": author, "reference": reference,
                        "chapter_number": meta.get("chapter_number"), "chapter_title": chapter,
                        "section_type": meta.get("section_type"), "excerpt": excerpt,
                        "citation": citation, "page_start": hit["page_start"], "page_end": hit["page_end"],
                        "reader_url": f"/read/{location['section_id']}?at={location['char_start']}&to={location['char_end']}"}
                if details:
                    item["technical"] = {"vector_rank": hit.get("vector_rank", rank if request.mode == "semantic" else None),
                        "bm25_rank": hit.get("bm25_rank", rank if request.mode == "keyword" else None),
                        "cosine_similarity": hit.get("cosine_similarity", hit.get("similarity")),
                        "bm25_score": hit.get("bm25_score"), "rrf_score": hit.get("rrf_score"),
                        "vector_rrf": hit.get("vector_rrf"), "bm25_rrf": hit.get("bm25_rrf")}
                results.append(item)
            response = {"query": request.query, "mode": request.mode, "results": results,
                        "show_technical_details": details}
            if details:
                timings["total_ms"] = round((time.perf_counter() - total_started) * 1000, 1)
                response["technical"] = {"timings": timings, "vector_candidates": len(vector_hits),
                                         "keyword_candidates": len(lexical_hits), "rank_constant": 60}
            return response
        finally:
            self._search_lock.release()
