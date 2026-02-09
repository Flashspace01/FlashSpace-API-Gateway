# OpenAI FastAPI Proxy (Simple)

Two endpoints:
- `POST /ask` (chat)
- `POST /embedding` (embeddings)

## VPS setup

1) Put your env vars on the VPS (example):

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_CHAT_MODEL="gpt-4o-mini"  
export OPENAI_EMBED_MODEL="text-embedding-3-small" 
```

2) Install and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Log file defaults to `proxy.log` in the same folder (or set `PROXY_LOG_FILE`).

## Local one-time testing with `.env.example`

If you temporarily put real keys in `.env.example` (not recommended long-term), you can load it like this:

```bash
export DOTENV_FILE=.env.example
uvicorn main:app --reload --port 8000
```

Important: remove real keys from `.env.example` before pushing to GitHub.

## Calling from local dev

### `/ask`

```python
import requests

r = requests.post(
    "https://your-domain.com/ask",
    json={"question": "Hello"},
    headers={
        "x-user": "alice"              # optional, helps identify callers in log
    },
    timeout=60,
)
print(r.json())
```

### `/embedding`

```python
import requests

r = requests.post(
    "https://your-domain.com/embedding",
    json={"input": "Some text to embed"},
    headers={
        "x-user": "alice",
    },
    timeout=60,
)
print(len(r.json()["vectors"][0]))
```

## Using with LangChain (ChatOpenAI + memory)

Your current `/ask` endpoint is a custom API, so `ChatOpenAI` can't use it directly.

This proxy also exposes OpenAI-compatible routes:
- `POST /v1/chat/completions`
- `POST /v1/embeddings`

So you can keep using LangChain (memory, chains, agents) and simply point it at your proxy.

Example:

```python
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

os.environ["OPENAI_API_KEY"] = "local-dummy"  # required by clients, but NOT used by your proxy
os.environ["OPENAI_BASE_URL"] = "https://your-domain.com"  # points to your FastAPI proxy

llm = ChatOpenAI(model="ignored-by-proxy")
emb = OpenAIEmbeddings(model="ignored-by-proxy")
```

Note: model names are enforced server-side in the proxy using `OPENAI_CHAT_MODEL` and `OPENAI_EMBED_MODEL`.
# proxy-server-openai-backend
