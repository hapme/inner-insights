# inner-insights

Explore your favourite philosopher's work through keyword search, semantic
search, and a continuous reading interface. Bring your own lawful texts;
the application does not include a book collection or a fixed list of authors.

Everything runs locally: Python encodes search queries and PostgreSQL stores
the text, embeddings, metadata, reader sections, and workspace preferences.
The website does not serve original source files.

## What you can do

- Search by **Keyword**, **Semantic**, or **Both** (the default).
- Select any number of authors. Selected authors are combined with **OR**;
  collection, book and chapter filters narrow that selection with **AND**.
- See the author, work, section and citation alongside each result.
- Open **Read more** at the matching passage, then continue backwards or
  forwards through that collection using its contents and navigation links.
- Return to the same query, selected authors, filters, results and scroll position.
- Enable optional search ranks, scores and timing in Settings. This preference
  is saved in PostgreSQL and is off by default.

This version is for a single local user. It has no accounts or public hosting
configuration. The default network binding exposes the app only to this PC.

## Requirements

- Windows with WSL2/Docker Desktop, or a Linux system with Docker Compose.
- Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Enough disk space for PostgreSQL, the embedding model, Python dependencies,
  and your own corpus. GPU-enabled Torch is a large dependency.
- An NVIDIA GPU is useful for bulk ingestion. Host-side CPU inference is also
  supported; it takes longer. A 6 GB GPU works with batches of 16 for this model.

The checked-in dependency lock targets the CUDA 12.8 Torch distribution on
Windows/Linux. For a CPU-only environment, see the CPU notes below. macOS is not
covered by the supplied CUDA environment or Compose GPU profile.

## 1. Obtain the source and install dependencies

Clone this repository, change into its directory, and run:

```powershell
uv sync --locked
```

This creates a project `.venv`; it does not install packages into global Python.
Use `uv run` for subsequent commands. uv reuses its package cache when possible.

## 2. Configure the database

Copy the template and edit the private copy:

```powershell
Copy-Item .env.example .env
```

On Linux, use `cp .env.example .env`. Set a strong `PGPASSWORD`. The default
database and user are both `inner_insights`; keep the same values in the app and
Compose environment. `.env` is ignored by Git and excluded from Docker builds.

Start Docker Desktop (if applicable), then:

```powershell
docker compose up -d postgres
docker compose ps
uv run python -m inner_insights.corpus init-db
```

The pinned database image supplies PostgreSQL, pgvector, and PostgreSQL BM25.
Compose keeps the data in a persistent Docker volume. Stopping or recreating
the container preserves it. Do not run `docker compose down -v` unless you
intend to delete your database volume.

`init-db` creates the 768-dimensional `book_chunks` table and vector extension.
It does not remove existing rows. The app uses `.env` automatically, so it does
not prompt for a password each time.

## 3. Prepare your own catalogue

Create the ignored local data directory and copy the example manifest:

```powershell
New-Item -ItemType Directory -Force data
Copy-Item examples/manifest.example.json data/manifest.json
New-Item -ItemType Directory -Force data/books
```

Edit `data/manifest.json` to describe one or more documents. Every record needs:

| Field | Meaning |
| --- | --- |
| `id` | A unique stable ID using letters, digits, `_` or `-`; do not reuse it for a different edition |
| `author` | The canonical display name used for search filters and citations |
| `title` | The work's display title |
| `path` | Source path relative to the manifest directory, such as `books/work.html` |
| `format` | `html`, `xhtml`, `txt`, `epub`, `pdf`, or `se-zip` |
| `source_url` | The edition's provenance page |
| `rights` | The reuse basis for this specific edition and translation |
| `download_url` | Optional explicit HTTPS file URL, needed only for the download stage |
| `translator` | Optional translator credit |
| `content_selector` | Optional CSS selector for the HTML body content |

Use one record per work. Reuse the exact same canonical author spelling for
different works by the same person. The current importer assigns one primary
author to each work; translators have a separate metadata field.

Prefer structured HTML or EPUB. EPUB imports follow the reading order in the
file's spine. HTML imports use headings and paragraphs; navigation, scripts,
and known publisher wrappers are removed. `se-zip` accepts a Standard Ebooks
source ZIP and reads its chapter XHTML. Plain text becomes a single section.
Generic PDF imports use extracted text per page; scanned image-only PDFs need
OCR first. No PDF viewer or download endpoint is created.

The application does not decide copyright eligibility for you. Verify the exact
edition, translation, introductions and applicable jurisdiction, and follow
the source's download terms. Free to read is not necessarily free to reproduce.
The placeholder manifest deliberately contains no usable book download URL.

Place your source files at the specified paths. Alternatively, after replacing
the placeholders with permitted direct file URLs, run:

```powershell
uv run python -m inner_insights.corpus download --manifest data/manifest.json
```

Downloads are sequential, pause at least two seconds between requests and reuse
cached files. This command does not discover books or crawl a website. Use an
approved mirror/export where the source requires one.

## 4. Extract and chunk the texts

```powershell
uv run python -m inner_insights.corpus chunk --manifest data/manifest.json --allow-model-download
```

The first run may download the tokenizer for `BAAI/bge-base-en-v1.5`. Omit
`--allow-model-download` on subsequent runs to use only cached model assets.

Each section is split into approximately 320-token windows with 48-token
overlap. Author, work and section context are included in `embedding_text`.
The actual budget is reduced for long metadata, and the final input must fit
the model's 512-token limit; text is never silently truncated.

Chunk files and an extraction report are written to `data/chunks`. Inspect
`report.json` and sample JSONL records before ingesting: confirm that section
headings, poetry, punctuation and body text survived extraction, and that
navigation or publisher material did not become content. Use
`content_selector` or clean a local source copy if a particular edition needs it.
Re-chunk before the first ingestion if you make corrections.

Every chunk keeps its exact section-relative Unicode character offsets. The
reader can therefore reconstruct continuous text without repeating overlaps.

## 5. Generate embeddings and store them

For this PC's NVIDIA GPU:

```powershell
uv run python -m inner_insights.corpus ingest --manifest data/manifest.json --device cuda --batch-size 16 --allow-model-download
```

Or let the importer choose GPU/CPU automatically:

```powershell
uv run python -m inner_insights.corpus ingest --manifest data/manifest.json --device auto --allow-model-download
```

The first ingestion downloads the model if permitted. Later runs can omit the
download flag. Embeddings are computed locally; passages are not sent to a
remote embedding API. GPU inference uses fp16, and normalized vectors are
stored as float32.

The model and revision are pinned. The importer refuses to mix a different
embedding model/revision into an existing database. It commits batches and
skips identical previously committed chunks, so an interrupted run can resume.
Changed input, metadata or precision under the same source identity is rejected
rather than silently overwriting existing embeddings. Use a new document ID
for a different edition; there is no automatic replacement/deletion command.

## 6. Build keyword search and prepare the reader

```powershell
uv run python -m inner_insights.corpus index
uv run python -m inner_insights.corpus prepare-reader
```

The first command creates the BM25 index if it is absent. PostgreSQL maintains
that index automatically as more chunks are inserted. It is not necessary to
rebuild the index after each import.

The second command creates the `inner_insights` schema and reconstructs each
collection's nonoverlapping section text from the stored chunks. It verifies
matching overlaps, exact offsets, sequential chunk order and complete coverage.
Inconsistent data fails preparation rather than inventing missing passages.
Preparation commits atomically per collection. Later runs reuse unchanged
collections. The web app also performs this preparation at startup.

## 7. Start exploring

```powershell
uv run python -m inner_insights
```

Open <http://127.0.0.1:8000>. Keep the terminal open; Ctrl+C stops the web app.
Docker/PostgreSQL must already be running. The app does not launch Docker
Desktop automatically.

The page opens while the reader and model prepare. Keyword search and reading
become available first; semantic search becomes available after model warmup.
One model stays loaded between requests. Keep the default single web worker to
avoid duplicating GPU memory.

Choose authors using the checkboxes. With none selected, search covers every
author. **All collections** searches across works; select a specific collection
to enable its book and chapter filters. Author choices come from PostgreSQL,
not a hard-coded list in the website. Original source files remain inaccessible.

## How retrieval works

- **Keyword:** PostgreSQL BM25 over context-enriched passage text.
- **Semantic:** BGE query embedding and pgvector cosine-distance retrieval.
- **Both:** candidates from both retrievers combined by Reciprocal Rank Fusion,
  using `sum(1 / (60 + rank))`. Raw BM25 and cosine scores are not added together.
- Filters apply before ranking to both retrieval paths. Selecting two authors
  includes either author; it does not require a passage to have both authors.

Vector retrieval is exact by default because this setup does not create an
HNSW index. This provides a useful correctness baseline. For a larger corpus,
you can add `USING hnsw (embedding vector_cosine_ops)` after benchmarking on
your hardware. The search SQL supports an HNSW cosine index and enables ordered
iterative scans for filtered queries. BM25/vector/RRF scores are not confidence
percentages. This release retrieves passages; it does not generate an LLM answer.

## CPU-only environments

The default Torch lock is CUDA-specific. To create a separate CPU environment
on supported Windows/Linux Python installations, change the Torch source:

```powershell
uv add torch --index pytorch=https://download.pytorch.org/whl/cpu
```

This intentionally changes your local project/lock configuration. Then use
`--device cpu` for ingestion and `INNER_INSIGHTS_DEVICE=cpu` in `.env` for the
website. CPU and GPU ingestion use different recorded precision; do not switch
precision midway through an already partially ingested document.

## Optional web application container

The host-side `uv` workflow above is the primary tested path. The Dockerfile
and optional `web` profile package a separate GPU-enabled application service:

```powershell
docker compose --profile web up -d --build web
docker compose --profile web logs -f web
```

Stop the native web process first so port 8000 is free. The container profile
requires NVIDIA GPU support in Docker and a populated model cache. Set
`INNER_INSIGHTS_MODEL_CACHE` to its absolute host path if the default
`~/.cache/huggingface` location is unsuitable. The cache is mounted read-only;
credentials are supplied at runtime. Linux containers need Linux dependencies,
so building this image downloads a separate Torch distribution rather than
reusing Windows binaries. The profile does not import your local books; run the
host import stages first, against the shared database.

Only application sources enter the Docker build context. Books, the project
root, manifests and PDFs are not mounted into the web container. This optional
GPU image configuration is validated statically; a complete image build is not
part of the host-side test suite.

## Repository privacy

The repository is source-only. `.gitignore` uses a root allowlist so downloaded
books, personal manifests, author catalogues, extraction output, database dumps,
logs, credentials and legacy local notes are excluded. Actual author names and
book titles must live in ignored data or PostgreSQL, never application defaults,
README examples or test fixtures. Tests use invented snippets only.

Before sharing a fork, inspect `git status`, `git diff --cached`, and
`git ls-files`. Keep your own exports/screenshots under ignored directories.
The application never mounts the workspace as a static directory; only its
explicit `inner_insights/static` assets are served. Moving a private file into
that directory would make it public to the local app, so do not store data there.

## Tests

```powershell
uv run python -m unittest discover -s tests -q
```

The ordinary suite uses synthetic data and does not require PostgreSQL or a
model download. With the web app running and a corpus ingested, opt into live
checks in PowerShell:

```powershell
$env:INNER_INSIGHTS_LIVE_TESTS = '1'
uv run python -m unittest discover -s tests -p test_web_live.py -v
Remove-Item Env:INNER_INSIGHTS_LIVE_TESTS
```

The live suite checks exact reader coverage, collection boundaries, search modes,
filters and persisted preferences. On Linux, prefix the command with
`INNER_INSIGHTS_LIVE_TESTS=1` instead. The preference test restores its previous
value afterward.

## Troubleshooting

- **Cannot connect to PostgreSQL:** start Docker Desktop, check
  `docker compose ps`, and confirm `.env` matches the initialized database.
- **Changing POSTGRES_PASSWORD did not change the password:** initialization
  variables affect a new volume only; an existing database keeps its credentials.
- **Model not in cache:** run chunk/ingest once with `--allow-model-download`.
  The web process intentionally uses cached weights only.
- **GPU out of memory:** reduce ingestion `--batch-size`, close other GPU-heavy
  applications, and keep one web process.
- **First search is slower:** filesystem/database caches may be cold; model
  startup happens once per web process. Settings can expose search-stage timings.
- **Missing or repetitive reading text:** inspect extraction output. The reader
  rejects inconsistent offsets; fixing an upstream source requires re-chunking
  and a distinct document identity rather than overriding saved chunks.
