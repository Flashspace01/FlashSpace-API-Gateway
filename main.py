import os
import time
import logging
from typing import Any

from fastapi import FastAPI, Request
from starlette.responses import JSONResponse
from pydantic import BaseModel
from openai import APIStatusError, OpenAI

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


if load_dotenv:
    dotenv_file = os.getenv("DOTENV_FILE")
    if dotenv_file:
        load_dotenv(dotenv_file, override=False)
    else:
        load_dotenv(override=False)


# --- Config (keep models ONLY on proxy) ---
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")



if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set")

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


def get_client_ip(request: Request) -> str:
    """Return the best-effort client IP (supports X-Forwarded-For)."""
    # If behind a reverse proxy (nginx), you can pass X-Forwarded-For.
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log each request to a plaintext log file with timestamp, IP, endpoint and latency."""
    start = time.time()
    ip = get_client_ip(request)
    endpoint = request.url.path
    method = request.method
    x_user = request.headers.get("x-user", "-")

    try:
        response = await call_next(request)
        ms = int((time.time() - start) * 1000)
        logger.info(f"{ip} | {x_user} | {method} {endpoint} | {response.status_code} | {ms}ms")
        return response
    except Exception as e:
        ms = int((time.time() - start) * 1000)
        logger.info(f"{ip} | {x_user} | {method} {endpoint} | 500 | {ms}ms | error={type(e).__name__}")
        raise


class AskRequest(BaseModel):
    """Request body for the simple chat endpoint."""
    question: str


class EmbeddingRequest(BaseModel):
    """Request body for the simple embedding endpoint."""
    input: Any  # string or array of strings


@app.get("/health")
def health():
    """Simple health check endpoint."""
    return {"ok": True}


@app.post("/chat")
def ask(payload: AskRequest):
    """Simple chat endpoint: accepts a question string and returns a single answer."""
    try:
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": payload.question}],
        )
        answer = resp.choices[0].message.content
        return {"answer": answer, "model": CHAT_MODEL}
    except APIStatusError as exc:
        return openai_error_response(exc)


@app.post("/embedding")
def embedding(payload: EmbeddingRequest):
    """Simple embeddings endpoint: returns raw vectors for the provided input(s)."""
    try:
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=payload.input,
        )
        # Return just vectors to keep it simple
        vectors = [item.embedding for item in resp.data]
        return {"vectors": vectors, "model": EMBED_MODEL}
    except APIStatusError as exc:
        return openai_error_response(exc)


@app.post("/embeddings")
def embeddings_alias(payload: EmbeddingRequest):
    """Alias for `/embedding` to avoid accidental 404s from clients calling `/embeddings`."""
    return embedding(payload)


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
        return openai_error_response(exc)


@app.post("/v1/embeddings")
async def v1_embeddings(request: Request):
    """OpenAI-compatible Embeddings endpoint for SDKs/LangChain (model enforced server-side)."""
    body = await request.json()
    if "input" not in body:
        return {"error": {"message": "'input' is required", "type": "invalid_request_error"}}

    try:
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=body.get("input"),
        )
        return resp.model_dump()
    except APIStatusError as exc:
        return openai_error_response(exc)
