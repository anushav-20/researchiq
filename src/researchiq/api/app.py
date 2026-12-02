"""FastAPI service for ResearchIQ."""

from __future__ import annotations

import logging
import secrets
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from .. import __version__
from ..config import Settings
from ..ingestion import PaperParseError
from ..pipeline import AskConfig, ResearchIQ
from ..research import ConversationMemory

log = logging.getLogger(__name__)
MAX_SESSIONS = 200


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = Field(
        default=None, max_length=64, description="Keeps conversation memory between calls"
    )
    paper_ids: list[str] | None = Field(default=None, max_length=50)
    top_k: int = Field(default=5, ge=1, le=20)
    rerank: bool = True
    verify: bool = True


class CompareRequest(BaseModel):
    paper_ids: list[str] = Field(min_length=2, max_length=10)


class GapsRequest(BaseModel):
    paper_ids: list[str] | None = Field(default=None, max_length=50)


def create_app(settings: Settings | None = None, riq: ResearchIQ | None = None) -> FastAPI:
    settings = settings or (riq.settings if riq else Settings.from_env())
    state: dict[str, ResearchIQ] = {}
    if riq:
        state["riq"] = riq
    sessions: OrderedDict[str, ConversationMemory] = OrderedDict()
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if "riq" not in state:
            built = ResearchIQ(settings)
            log.info(
                "ResearchIQ ready: %d chunks loaded, embedder=%s",
                built.index.load(),
                built.index.embedder.name,
            )
            state["riq"] = built
        yield

    app = FastAPI(
        title="ResearchIQ",
        version=__version__,
        lifespan=lifespan,
        description="Grounded Q&A, comparison, gap detection and summaries over research papers.",
    )

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key and not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")

    def get_riq() -> ResearchIQ:
        return state["riq"]

    def memory_for(session_id: str | None) -> ConversationMemory | None:
        if not session_id:
            return None
        with lock:
            memory = sessions.get(session_id) or ConversationMemory(settings.memory_turns)
            sessions[session_id] = memory
            sessions.move_to_end(session_id)
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
            return memory

    def need(riq: ResearchIQ, ids: list[str]) -> None:
        unknown = [i for i in ids if i not in riq.index.papers]
        if unknown:
            raise HTTPException(status_code=404, detail=f"Unknown paper id(s): {', '.join(unknown)}")

    @app.get("/api/health")
    def health(r: ResearchIQ = Depends(get_riq)) -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "papers": len(r.index.papers),
            "chunks": len(r.index),
            "embedder": r.index.embedder.name,
            "reranker": r.reranker.name,
            "llm": r.llm.name if r.llm else "extractive",
        }

    @app.get("/api/papers", dependencies=[Depends(require_key)])
    def papers(r: ResearchIQ = Depends(get_riq)) -> list[dict[str, object]]:
        return [asdict(p) for p in r.index.list_papers()]

    @app.post("/api/papers", dependencies=[Depends(require_key)], status_code=201)
    def upload(files: list[UploadFile] = File(...), r: ResearchIQ = Depends(get_riq)) -> dict[str, list]:
        limit = settings.max_upload_mb * 1024 * 1024
        indexed, errors = [], []
        for f in files:
            name = Path(f.filename or "upload.pdf").name
            if Path(name).suffix.lower() not in settings.allowed_extensions:
                errors.append({"file": name, "error": "Only PDF files are supported"})
                continue
            data = f.file.read(limit + 1)
            if len(data) > limit:
                errors.append({"file": name, "error": f"File exceeds {settings.max_upload_mb} MB"})
                continue
            try:
                indexed.append(asdict(r.add_pdf_bytes(name, data)))
            except PaperParseError as exc:
                errors.append({"file": name, "error": str(exc)})
            except Exception:
                log.exception("failed to ingest %s", name)
                errors.append({"file": name, "error": "Could not parse this file"})
        if indexed:
            r.index.save()
        if not indexed:
            raise HTTPException(status_code=422, detail=errors)
        return {"indexed": indexed, "errors": errors}

    @app.delete("/api/papers/{paper_id}", dependencies=[Depends(require_key)])
    def delete(paper_id: str, r: ResearchIQ = Depends(get_riq)) -> dict[str, str]:
        if not r.index.remove_paper(paper_id):
            raise HTTPException(status_code=404, detail="Paper not found")
        r.index.save()
        return {"deleted": paper_id}

    @app.post("/api/ask", dependencies=[Depends(require_key)])
    def ask(body: AskRequest, r: ResearchIQ = Depends(get_riq)) -> dict[str, object]:
        need(r, body.paper_ids or [])
        cfg = AskConfig(top_k=body.top_k, rerank=body.rerank, verify=body.verify)
        return r.ask(body.question, memory_for(body.session_id), cfg, body.paper_ids).to_dict()

    @app.delete("/api/sessions/{session_id}", dependencies=[Depends(require_key)])
    def reset(session_id: str) -> dict[str, str]:
        with lock:
            sessions.pop(session_id, None)
        return {"reset": session_id}

    @app.get("/api/search", dependencies=[Depends(require_key)])
    def search(
        q: str = Query(min_length=2, max_length=500),
        k: int = Query(8, ge=1, le=30),
        mode: str = Query("hybrid", pattern="^(hybrid|vector|bm25)$"),
        r: ResearchIQ = Depends(get_riq),
    ) -> list[dict[str, object]]:
        return [{**x.brief(), "text": x.chunk.text} for x in r.search(q, k, mode)]

    @app.get("/api/papers/{paper_id}/summary", dependencies=[Depends(require_key)])
    def summary(paper_id: str, r: ResearchIQ = Depends(get_riq)) -> dict[str, object]:
        need(r, [paper_id])
        s = r.summarize(paper_id)
        return {**s.to_dict(), "markdown": s.to_markdown()}

    @app.post("/api/compare", dependencies=[Depends(require_key)])
    def compare(body: CompareRequest, r: ResearchIQ = Depends(get_riq)) -> dict[str, object]:
        need(r, body.paper_ids)
        c = r.compare(body.paper_ids)
        return {**c.to_dict(), "markdown": c.to_markdown()}

    @app.post("/api/gaps", dependencies=[Depends(require_key)])
    def gaps(body: GapsRequest, r: ResearchIQ = Depends(get_riq)) -> dict[str, object]:
        need(r, body.paper_ids or [])
        g = r.research_gaps(body.paper_ids)
        return {**g.to_dict(), "markdown": g.to_markdown()}

    return app


app = create_app()
