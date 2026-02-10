import os
import logging
from typing import Any
from pathlib import Path

from fastapi import FastAPI, Request
from starlette.responses import JSONResponse
from pydantic import BaseModel
from openai import APIStatusError, OpenAI

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


def _fallback_load_env_file(path: Path) -> None:
    """Minimal .env loader used when python-dotenv isn't installed."""
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


base_dir = Path(__file__).resolve().parent

dotenv_candidates: list[Path] = []
dotenv_file = os.getenv("DOTENV_FILE")
if dotenv_file and dotenv_file.strip():
    p = Path(dotenv_file.strip())
    if not p.is_absolute():
        p = base_dir / p
    dotenv_candidates.append(p)

# Always fall back to .env next to main.py (common local-dev case)
dotenv_candidates.append(base_dir / ".env")

for candidate in dotenv_candidates:
    if candidate.exists() and candidate.is_file():
        if load_dotenv:
            load_dotenv(candidate, override=False)
        else:
            _fallback_load_env_file(candidate)
        break


# --- Config (keep models ONLY on proxy) ---
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Set it as an environment variable or put it in a local .env file. "
        "If your env file is not named .env, set DOTENV_FILE (e.g. DOTENV_FILE=.env.local)."
    )

LOG_FILE = os.getenv("PROXY_LOG_FILE", "proxy.log")

# --- Logging (simple text file) ---
logger = logging.getLogger("proxy")
logger.setLevel(logging.INFO)
_file_handler = logging.FileHandler(LOG_FILE)
_file_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
logger.addHandler(_file_handler)

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="OpenAI Proxy", version="1.0")


def openai_error_response(exc: APIStatusError) -> JSONResponse:
    """Convert OpenAI SDK API errors into an HTTP response for clients."""
    payload = exc.body
    if not isinstance(payload, dict):
        payload = {
            "error": {
                "message": str(exc),
                "type": "openai_api_error",
            }
        }
    return JSONResponse(status_code=getattr(exc, "status_code", 500), content=payload)


def _client_ip(request: Request) -> str:
    """Return the connected client IP (no proxy header parsing)."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class AskRequest(BaseModel):
    """Request body for the simple chat endpoint."""
    question: str


class EmbeddingRequest(BaseModel):
    """Request body for the simple embedding endpoint."""
    input: Any  # string or array of strings


@app.get("/health")
def health():
    """Simple health check endpoint."""
    logger.info("handler=/health | event=ok")
    return {"ok": True}


@app.post("/chat")
def ask(payload: AskRequest, request: Request):
    """Simple chat endpoint: accepts a question string and returns a single answer."""
    try:
        logger.info(f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /chat")
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": payload.question}],
        )
        answer = resp.choices[0].message.content
        return {"answer": answer, "model": CHAT_MODEL}
    except APIStatusError as exc:
        logger.info(
            f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /chat | openai_status={getattr(exc, 'status_code', 'unknown')}"
        )
        return openai_error_response(exc)


@app.post("/embedding")
def embedding(payload: EmbeddingRequest, request: Request):
    """Simple embeddings endpoint: returns raw vectors for the provided input(s)."""
    try:
        logger.info(f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /embedding")
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=payload.input,
        )
        # Return just vectors to keep it simple
        vectors = [item.embedding for item in resp.data]
        return {"vectors": vectors, "model": EMBED_MODEL}
    except APIStatusError as exc:
        logger.info(
            f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /embedding | openai_status={getattr(exc, 'status_code', 'unknown')}"
        )
        return openai_error_response(exc)


@app.post("/embeddings")
def embeddings_alias(payload: EmbeddingRequest, request: Request):
    """Alias for `/embedding` to avoid accidental 404s from clients calling `/embeddings`."""
    return embedding(payload, request)


# --- OpenAI-compatible endpoints for LangChain / OpenAI SDKs ---
# Point your client to base_url = "https://your-domain.com" and it can call
# /v1/chat/completions and /v1/embeddings without ever needing the real API key.


@app.post("/v1/chat/completions")
async def v1_chat_completions(request: Request):
    """OpenAI-compatible Chat Completions endpoint for SDKs/LangChain (model enforced server-side)."""
    body = await request.json()
    messages = body.get("messages")
    if not messages:
        return {"error": {"message": "'messages' is required", "type": "invalid_request_error"}}

    try:
        logger.info(f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /v1/chat/completions")
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=body.get("temperature"),
            max_tokens=body.get("max_tokens"),
            top_p=body.get("top_p"),
            presence_penalty=body.get("presence_penalty"),
            frequency_penalty=body.get("frequency_penalty"),
            stop=body.get("stop"),
            n=body.get("n"),
            stream=False,
        )
        return resp.model_dump()
    except APIStatusError as exc:
        logger.info(
            f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /v1/chat/completions | openai_status={getattr(exc, 'status_code', 'unknown')}"
        )
        return openai_error_response(exc)


@app.post("/v1/embeddings")
async def v1_embeddings(request: Request):
    """OpenAI-compatible Embeddings endpoint for SDKs/LangChain (model enforced server-side)."""
    body = await request.json()
    if "input" not in body:
        return {"error": {"message": "'input' is required", "type": "invalid_request_error"}}

    try:
        logger.info(f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /v1/embeddings")
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=body.get("input"),
        )
        return resp.model_dump()
    except APIStatusError as exc:
        logger.info(
            f"{_client_ip(request)} | {request.headers.get('x-user','-')} | POST /v1/embeddings | openai_status={getattr(exc, 'status_code', 'unknown')}"
        )
        return openai_error_response(exc)


