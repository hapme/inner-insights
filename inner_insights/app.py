"""Local-only web surface. Only the explicit static directory is ever served."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .engine import BusyError, Engine, NotReadyError

STATIC = Path(__file__).resolve().parent / "static"


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["keyword", "semantic", "both"] = "both"
    collection_id: int | None = Field(default=None, ge=1)
    authors: list[str] = Field(default_factory=list, max_length=100)
    book_number: int | None = Field(default=None, ge=1)
    section_id: int | None = Field(default=None, ge=1)
    top_k: int = Field(default=10, ge=1, le=30)


class SettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    show_technical_details: StrictBool


def create_app(engine=None):
    service = engine or Engine()

    @asynccontextmanager
    async def lifespan(app):
        service.start()
        yield
        service.close()

    app = FastAPI(title="inner-insights", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.engine = service
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
            "frame-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(NotReadyError)
    async def not_ready(request, error):
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.exception_handler(BusyError)
    async def busy(request, error):
        return JSONResponse({"detail": str(error)}, status_code=429)

    def same_origin(request):
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "This setting can only be changed from this workspace.")

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/read/start")
    def read_start(collection: int = Query(ge=1), end: bool = False):
        bounds = service.require_reader().boundaries(collection)
        target = bounds["last_id"] if end else bounds["first_id"]
        if target is None:
            raise HTTPException(404, "Collection not found")
        return RedirectResponse(f"/read/{target}")

    @app.get("/read/{section_id:int}")
    def reader_page(section_id: int):
        return FileResponse(STATIC / "reader.html")

    @app.get("/api/status")
    def status():
        return service.status()

    @app.get("/api/health")
    def health():
        return JSONResponse({"ready": service.reader_ready}, status_code=200 if service.reader_ready else 503)

    @app.post("/api/retry")
    def retry(request: Request):
        same_origin(request)
        service.start()
        return service.status()

    @app.get("/api/collections")
    def collections():
        return service.require_reader().collections()

    @app.get("/api/authors")
    def authors():
        return service.require_reader().authors()

    @app.get("/api/collections/{collection_id}/books")
    def books(collection_id: int):
        return service.require_reader().books(collection_id)

    @app.get("/api/collections/{collection_id}/contents")
    def contents(collection_id: int, book_number: int | None = Query(default=None, ge=1),
                 kind: Literal["collection_front_matter", "appendix"] | None = None):
        return service.require_reader().contents(collection_id, book_number, kind)

    @app.get("/api/reader/sections/{section_id}")
    def section(section_id: int):
        data = service.require_reader().section(section_id)
        if data is None:
            raise HTTPException(404, "Reading section not found")
        return data

    @app.get("/api/collections/{collection_id}/boundaries")
    def boundaries(collection_id: int):
        return service.require_reader().boundaries(collection_id)

    @app.get("/api/settings")
    def settings():
        return service.require_reader().settings()

    @app.put("/api/settings")
    def update_settings(body: SettingsRequest, request: Request):
        same_origin(request)
        return service.require_reader().update_settings(body.show_technical_details)

    @app.post("/api/search")
    def search(body: SearchRequest):
        if not body.query.strip():
            raise HTTPException(422, "Enter a question or a phrase.")
        try:
            return service.search(body)
        except ValueError as error:
            # Input problems are safe, bounded messages; never return DB exceptions.
            raise HTTPException(422, str(error)) from None

    # Never mount the repository, source folder, model cache, or uploaded files.
    # There is no /pdf, arbitrary-file endpoint, or fallback directory listing.
    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
    return app


app = create_app()
