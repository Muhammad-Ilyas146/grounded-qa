import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from grounded_qa.config import Settings, get_settings
from grounded_qa.generate import Answerer
from grounded_qa.ingest import SUPPORTED, chunk_documents, load_documents
from grounded_qa.retrieval import Retriever, build_embedder


class State:
    retriever: Retriever
    n_docs: int = 0


state = State()


def build_index(settings: Settings) -> None:
    docs = load_documents(settings.docs_dir)
    chunks = chunk_documents(docs, settings.chunk_words, settings.chunk_overlap)
    embedder = build_embedder(settings) if settings.retriever != "bm25" else None
    state.retriever = Retriever(
        chunks, settings.retriever, embedder, settings.contextual_headers, settings.cache_dir
    )
    state.n_docs = len(docs)


@asynccontextmanager
async def lifespan(_: FastAPI):
    build_index(get_settings())
    yield


app = FastAPI(
    title="grounded-qa",
    description="Ask questions about a document collection and get answers with citations. "
    "Retrieval is BM25, dense or hybrid; answers refuse instead of guessing.",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=20)


class Source(BaseModel):
    n: int
    chunk_id: str
    document: str
    section: str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[Source]
    retrieved: list[Source]
    latency_ms: int


def _sources(hits) -> list[Source]:
    return [
        Source(
            n=i,
            chunk_id=h.chunk.id,
            document=h.chunk.doc_title,
            section=h.chunk.section,
            text=h.chunk.text,
            score=round(h.score, 4),
        )
        for i, h in enumerate(hits, 1)
    ]


def get_answerer() -> Answerer:
    settings = get_settings()
    if not settings.llm_configured:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No LLM configured. Set LLM_API_KEY / LLM_BASE_URL, or use /search.",
        )
    return Answerer(
        settings.llm_model, base_url=settings.llm_base_url, api_key=settings.llm_api_key
    )


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "documents": state.n_docs,
        "chunks": len(state.retriever.chunks),
        "retriever": s.retriever,
        "llm_configured": s.llm_configured,
    }


@app.get("/search", response_model=list[Source])
def search(q: str = Query(min_length=2), k: int = Query(5, ge=1, le=20)) -> list[Source]:
    """Retrieval only. Works without any LLM configured."""
    return _sources(state.retriever.search(q, k))


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, answerer: Answerer = Depends(get_answerer)) -> AskResponse:
    hits = state.retriever.search(body.question, body.k)
    result = answerer.answer(body.question, hits)
    sources = _sources(hits)
    return AskResponse(
        answer=result.text,
        refused=result.refused,
        citations=[sources[n - 1] for n in result.citations],
        retrieved=sources,
        latency_ms=result.latency_ms,
    )


@app.post("/documents", status_code=status.HTTP_201_CREATED)
def upload_document(file: UploadFile) -> dict:
    """Add a .md, .txt or .pdf document and rebuild the index."""
    settings = get_settings()
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Supported types: {', '.join(sorted(SUPPORTED))}",
        )
    target = Path(settings.docs_dir) / name
    with target.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    build_index(settings)
    return {"document": name, "documents": state.n_docs, "chunks": len(state.retriever.chunks)}
