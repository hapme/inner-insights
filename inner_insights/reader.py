"""Prepare and serve continuous reading text entirely from PostgreSQL.

Search chunks overlap. Their section-relative character offsets let us recover
the original extracted section exactly, without rereading or serving a PDF.
Every overlap is verified before text is stored; inconsistent data fails closed.
"""
from __future__ import annotations

from itertools import groupby
import logging
import re

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

LOGGER = logging.getLogger("inner_insights.reader")
READER_VERSION = 1
PREPARE_LOCK = 571038821

SCHEMA = """
CREATE SCHEMA IF NOT EXISTS inner_insights;
CREATE TABLE IF NOT EXISTS inner_insights.settings (
    id integer PRIMARY KEY CHECK (id = 1),
    show_technical_details boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO inner_insights.settings(id) VALUES (1) ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS inner_insights.collections (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_file text NOT NULL UNIQUE,
    dataset_sha256 text NOT NULL,
    title text NOT NULL,
    chunk_count integer NOT NULL DEFAULT 0,
    section_count integer NOT NULL DEFAULT 0,
    book_count integer NOT NULL DEFAULT 0,
    chapter_count integer NOT NULL DEFAULT 0,
    reader_version integer NOT NULL DEFAULT 0,
    prepared_at timestamptz
);
ALTER TABLE inner_insights.collections ADD COLUMN IF NOT EXISTS author text;
CREATE TABLE IF NOT EXISTS inner_insights.sections (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    collection_id bigint NOT NULL REFERENCES inner_insights.collections(id),
    source_section_number integer NOT NULL,
    position integer NOT NULL,
    section_type text NOT NULL,
    title text NOT NULL,
    book_number integer,
    book_title text,
    cover_title text,
    chapter_number integer,
    chapter_title text,
    content text NOT NULL,
    char_length integer NOT NULL CHECK (char_length = length(content)),
    word_count integer NOT NULL,
    page_start integer NOT NULL,
    page_end integer NOT NULL,
    metadata jsonb NOT NULL,
    UNIQUE(collection_id, source_section_number),
    UNIQUE(collection_id, position)
);
CREATE INDEX IF NOT EXISTS reader_sections_book
ON inner_insights.sections(collection_id, book_number, position);
CREATE TABLE IF NOT EXISTS inner_insights.chunk_locations (
    chunk_id bigint PRIMARY KEY REFERENCES public.book_chunks(id) ON DELETE CASCADE,
    section_id bigint NOT NULL REFERENCES inner_insights.sections(id) ON DELETE CASCADE,
    char_start integer NOT NULL,
    char_end integer NOT NULL CHECK (char_end > char_start)
);
CREATE INDEX IF NOT EXISTS reader_chunk_section ON inner_insights.chunk_locations(section_id);
"""


class ReaderIntegrityError(ValueError):
    pass


def section_title(meta):
    if meta.get("chapter_title"):
        return meta["chapter_title"]
    if meta.get("chapter_number") is not None:
        return f"Chapter {meta['chapter_number']}"
    if meta.get("section_title"):
        return meta["section_title"]
    return {"collection_front_matter": "Introduction", "book_text": "Collected text",
            "appendix": "Appendix"}.get(meta.get("section_type"), "Reading")


def reconstruct_section(rows):
    """Return exact non-overlapping text plus chunk-to-character mappings.

    An unrepresented gap cannot be guessed safely. Neither can mismatching
    overlap text. Both conditions abort preparation instead of losing content.
    Offsets are Unicode code points, matching Python and our original chunker.
    """
    text, mappings = "", []
    first_meta = rows[0]["metadata"]
    common = ("section_number", "section_type", "book_number", "book_title",
              "chapter_number", "chapter_title")
    for index, row in enumerate(rows):
        meta, content = row["metadata"], row["content"]
        if any(meta.get(key) != first_meta.get(key) for key in common):
            raise ReaderIntegrityError("Inconsistent section metadata")
        start, end = meta.get("section_char_start"), meta.get("section_char_end")
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ReaderIntegrityError("Invalid stored character range")
        if meta.get("chunk_in_section") != index or len(content) != end - start:
            raise ReaderIntegrityError("Chunk order or text length does not match offsets")
        if start > len(text):
            raise ReaderIntegrityError("Gap in stored reading text")
        overlap_end = min(end, len(text))
        if text[start:overlap_end] != content[:overlap_end - start]:
            raise ReaderIntegrityError("Overlapping passages disagree")
        if end > len(text):
            text += content[len(text) - start:]
        mappings.append((row["id"], start, end))
    return text, mappings


def paragraphs(text):
    """Preserve original section offsets for highlights, including astral characters."""
    result, start = [], 0
    for match in re.finditer(r"\n\n+", text):
        if match.start() > start:
            result.append({"start": start, "end": match.start(), "text": text[start:match.start()]})
        start = match.end()
    if start < len(text):
        result.append({"start": start, "end": len(text), "text": text[start:]})
    return result


def query(conn, sql, params=()):
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(sql, params).fetchall()


def prepare_reader(pool, progress=lambda message: None):
    """An atomic, streaming migration for each dataset; no source chunks are edited."""
    with pool.connection() as writer:
        writer.execute(SCHEMA)
        writer.execute("SELECT pg_advisory_lock(%s)", (PREPARE_LOCK,))
        try:
            datasets = query(writer, """
                SELECT source_file, dataset_sha256, count(*)::integer AS chunks
                FROM public.book_chunks GROUP BY source_file,dataset_sha256
                ORDER BY min(id)
            """)
            if len({d["source_file"] for d in datasets}) != len(datasets):
                raise ReaderIntegrityError("A source contains mixed dataset fingerprints")
            for dataset in datasets:
                if not dataset["dataset_sha256"]:
                    raise ReaderIntegrityError("Missing source dataset fingerprint")
                current = query(writer, """
                    SELECT c.*, (SELECT count(*) FROM inner_insights.chunk_locations l
                      JOIN inner_insights.sections s ON s.id=l.section_id
                      WHERE s.collection_id=c.id) AS mapped_chunks
                    FROM inner_insights.collections c WHERE source_file=%s
                """, (dataset["source_file"],))
                if current and (current[0]["reader_version"] == READER_VERSION
                                and current[0]["dataset_sha256"] == dataset["dataset_sha256"]
                                and current[0]["chunk_count"] == dataset["chunks"]
                                and current[0]["mapped_chunks"] == dataset["chunks"]):
                    continue
                progress("Preparing continuous reading text")
                with writer.transaction():
                    collection = writer.execute("""
                        INSERT INTO inner_insights.collections(source_file,dataset_sha256,title)
                        VALUES (%s,%s,%s) ON CONFLICT(source_file) DO UPDATE
                        SET dataset_sha256=excluded.dataset_sha256 RETURNING id
                    """, (dataset["source_file"], dataset["dataset_sha256"], "Collected discourses")).fetchone()[0]
                    source_meta = writer.execute("SELECT metadata FROM public.book_chunks WHERE source_file=%s ORDER BY chunk_number LIMIT 1",
                                                 (dataset["source_file"],)).fetchone()[0]
                    writer.execute("UPDATE inner_insights.collections SET author=coalesce(%s,author),title=coalesce(%s,title) WHERE id=%s",
                                   (source_meta.get("author"), source_meta.get("collection_title"), collection))
                    writer.execute("DELETE FROM inner_insights.sections WHERE collection_id=%s", (collection,))
                    mapped, count, chapter_count, books = 0, 0, 0, set()
                    # Use a separate consistent read cursor. Only one section of
                    # body text is buffered, not the complete collection.
                    with pool.connection() as source, source.transaction():
                        source.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                        with source.cursor(name="inner_insights_reader_source", row_factory=dict_row) as cursor:
                            cursor.itersize = 500
                            cursor.execute("""
                                SELECT id,content,page_start,page_end,metadata
                                FROM public.book_chunks WHERE source_file=%s AND dataset_sha256=%s
                                ORDER BY (metadata->>'section_number')::integer,
                                         (metadata->>'chunk_in_section')::integer,id
                            """, (dataset["source_file"], dataset["dataset_sha256"]))
                            for number, group in groupby(cursor, lambda row: row["metadata"].get("section_number")):
                                if type(number) is not int:
                                    raise ReaderIntegrityError("Missing section order")
                                rows = list(group)
                                text, locations = reconstruct_section(rows)
                                meta = rows[0]["metadata"]
                                if meta.get("partial_at_range_end"):
                                    raise ReaderIntegrityError("Source has an incomplete final section")
                                section_id = writer.execute("""
                                    INSERT INTO inner_insights.sections(
                                      collection_id,source_section_number,position,section_type,title,
                                      book_number,book_title,cover_title,chapter_number,chapter_title,
                                      content,char_length,word_count,page_start,page_end,metadata)
                                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                                    RETURNING id
                                """, (collection, number, count, meta.get("section_type", "text"),
                                      section_title(meta), meta.get("book_number"), meta.get("book_title"),
                                      meta.get("cover_title"), meta.get("chapter_number"), meta.get("chapter_title"),
                                      text, len(text), len(text.split()), rows[0]["page_start"],
                                      rows[-1]["page_end"], Jsonb(meta))).fetchone()[0]
                                with writer.cursor() as target:
                                    target.executemany("""
                                        INSERT INTO inner_insights.chunk_locations(chunk_id,section_id,char_start,char_end)
                                        VALUES (%s,%s,%s,%s)
                                    """, [(chunk_id, section_id, start, end) for chunk_id, start, end in locations])
                                mapped += len(locations)
                                count += 1
                                chapter_count += meta.get("section_type") == "chapter"
                                if meta.get("book_number") is not None:
                                    books.add(meta["book_number"])
                                if count % 500 == 0:
                                    progress(f"Preparing reading text · {count:,} sections")
                    if mapped != dataset["chunks"]:
                        raise ReaderIntegrityError("Not every chunk has a reading location")
                    writer.execute("""
                        UPDATE inner_insights.collections SET chunk_count=%s,section_count=%s,
                          book_count=%s,chapter_count=%s,reader_version=%s,prepared_at=now()
                        WHERE id=%s
                    """, (mapped, count, len(books), chapter_count, READER_VERSION, collection))
                    LOGGER.info("Prepared reader: %s sections, %s mapped chunks", count, mapped)
        finally:
            writer.execute("SELECT pg_advisory_unlock(%s)", (PREPARE_LOCK,))


class ReaderRepository:
    def __init__(self, pool):
        self.pool = pool

    def collections(self):
        with self.pool.connection() as conn:
            return query(conn, """
                SELECT id,title,author,chunk_count,section_count,book_count,chapter_count
                FROM inner_insights.collections WHERE reader_version=%s ORDER BY id
            """, (READER_VERSION,))

    def authors(self):
        with self.pool.connection() as conn:
            return query(conn, """SELECT author AS name,sum(chunk_count)::integer AS chunk_count,
                count(*)::integer AS collections FROM inner_insights.collections
                WHERE author IS NOT NULL AND reader_version=%s GROUP BY author ORDER BY lower(author)""", (READER_VERSION,))

    def source_details(self):
        with self.pool.connection() as conn:
            return {row['source_file']: row for row in query(conn,
                "SELECT source_file,title,author FROM inner_insights.collections WHERE reader_version=%s", (READER_VERSION,))}

    def collection(self, collection_id):
        with self.pool.connection() as conn:
            rows = query(conn, "SELECT * FROM inner_insights.collections WHERE id=%s", (collection_id,))
            return rows[0] if rows else None

    def books(self, collection_id):
        with self.pool.connection() as conn:
            return query(conn, """
                SELECT book_number,coalesce(max(cover_title),min(book_title)) AS title,
                       count(*)::integer AS sections,min(position) AS position,
                       (array_agg(id ORDER BY position))[1] AS first_section_id
                FROM inner_insights.sections WHERE collection_id=%s AND book_number IS NOT NULL
                GROUP BY book_number ORDER BY min(position)
            """, (collection_id,))

    def contents(self, collection_id, book_number=None, kind=None):
        conditions, params = ["collection_id=%s"], [collection_id]
        if book_number is not None:
            conditions.append("book_number=%s")
            params.append(book_number)
        if kind is not None:
            conditions.append("section_type=%s")
            params.append(kind)
        with self.pool.connection() as conn:
            return query(conn, """
                SELECT id,position,section_type,title,book_number,book_title,chapter_number,
                       chapter_title,word_count FROM inner_insights.sections WHERE
            """ + " AND ".join(conditions) + " ORDER BY position", params)

    def boundaries(self, collection_id):
        with self.pool.connection() as conn:
            rows = query(conn, """
                SELECT (array_agg(id ORDER BY position))[1] AS first_id,
                       (array_agg(id ORDER BY position DESC))[1] AS last_id,count(*)::integer AS count
                FROM inner_insights.sections WHERE collection_id=%s
            """, (collection_id,))
            return rows[0]

    def section_meta(self, section_id):
        with self.pool.connection() as conn:
            rows = query(conn, """
                SELECT id,collection_id,source_section_number,position,book_number,title
                FROM inner_insights.sections WHERE id=%s
            """, (section_id,))
            return rows[0] if rows else None

    def section(self, section_id):
        with self.pool.connection() as conn:
            rows = query(conn, """
                SELECT s.id,s.collection_id,s.position,s.section_type,s.title,s.book_number,
                       s.book_title,s.chapter_number,s.chapter_title,s.content,s.char_length,
                       s.word_count,s.page_start,s.page_end,c.title AS collection_title,
                       c.section_count,c.author,
                       (SELECT id FROM inner_insights.sections WHERE collection_id=s.collection_id
                         AND position<s.position ORDER BY position DESC LIMIT 1) AS previous_id,
                       (SELECT id FROM inner_insights.sections WHERE collection_id=s.collection_id
                         AND position>s.position ORDER BY position LIMIT 1) AS next_id
                FROM inner_insights.sections s JOIN inner_insights.collections c ON c.id=s.collection_id
                WHERE s.id=%s
            """, (section_id,))
            if not rows:
                return None
            result = rows[0]
            result["paragraphs"] = paragraphs(result.pop("content"))
            return result

    def locations(self, chunk_ids):
        if not chunk_ids:
            return {}
        with self.pool.connection() as conn:
            rows = query(conn, """
                SELECT chunk_id,section_id,char_start,char_end
                FROM inner_insights.chunk_locations WHERE chunk_id=ANY(%s)
            """, (chunk_ids,))
            return {row["chunk_id"]: row for row in rows}

    def settings(self):
        with self.pool.connection() as conn:
            return query(conn, "SELECT show_technical_details FROM inner_insights.settings WHERE id=1")[0]

    def update_settings(self, value):
        with self.pool.connection() as conn:
            conn.execute("""
                UPDATE inner_insights.settings SET show_technical_details=%s,updated_at=now() WHERE id=1
            """, (value,))
        return self.settings()
