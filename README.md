# OpenAI FastAPI Proxy Server

A secure FastAPI proxy that hides your OpenAI API key and exposes OpenAI-compatible endpoints for:

* Chat
* Embeddings
* LangChain / OpenAI SDK usage

The API key stays **only on the server**.
Teammates can work locally without access to the real key.

---

## Features

* Server-side model enforcement
* OpenAI-compatible routes
* Request logging (IP, user, latency)
* Health check endpoint
* Optional `.env` loading
* Works with LangChain / OpenAI SDK
* Embedding + Chat support

---

## Endpoints

### Health

```
GET /health
```

Response:

```
{"ok": true}
```

---

### Simple Chat

```
POST /chat
```

Request:

```json
{
  "question": "Hello"
}
```

Response:

```json
{
  "answer": "Hi!",
  "model": "gpt-4o-mini"
}
```

---

### Simple Embedding

```
POST /embedding
```

Request:

```json
{
  "input": "Text to embed"
}
```

Response:

```json
{
  "vectors": [[...]],
  "model": "text-embedding-3-small"
}
```

Alias:

```
POST /embeddings
```

---

## OpenAI-Compatible Endpoints

Use these for LangChain or OpenAI SDK:

| Endpoint               | Purpose    |
| ---------------------- | ---------- |
| `/v1/chat/completions` | Chat       |
| `/v1/embeddings`       | Embeddings |

The model sent by the client is **ignored**.
Server enforces models using environment variables.

---

## Environment Variables

Set these on your VPS:

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_CHAT_MODEL="gpt-4o-mini"
export OPENAI_EMBED_MODEL="text-embedding-3-small"
export PROXY_LOG_FILE="proxy.log"
```

Never put a real key in `.env.example`. Keep it as a template only.
For local testing, put real secrets in a local `.env` file (gitignored).

Optional:

```bash
export DOTENV_FILE=.env
```

---

## Installation (VPS)

### 1. Clone project

```bash
git clone <your-repo>
cd proxy-server-openai-backend
```

### 2. Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## Running with Docker (Recommended)

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -r requirements.txt

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Build & Run

```bash
docker build -t openai-proxy .
docker run -d \
  -p 8000:8000 \
  -e OPENAI_API_KEY=sk-... \
  -e OPENAI_CHAT_MODEL=gpt-4o-mini \
  -e OPENAI_EMBED_MODEL=text-embedding-3-small \
  --name openai-proxy \
  openai-proxy
```

---

## Calling from Local Development

### Chat

```python
import requests

r = requests.post(
    "https://your-domain.com/chat",
    json={"question": "Hello"},
    headers={"x-user": "alice"},
    timeout=60
)

print(r.json())
```

---

### Embedding

```python
import requests

r = requests.post(
    "https://your-domain.com/embedding",
    json={"input": "Some text"},
    headers={"x-user": "alice"},
    timeout=60
)

print(len(r.json()["vectors"][0]))
```

---

## Using with LangChain

```python
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Dummy key (required by client but not used)
os.environ["OPENAI_API_KEY"] = "dummy"

# Point to your proxy
os.environ["OPENAI_BASE_URL"] = "https://your-domain.com"

llm = ChatOpenAI(model="ignored")
embeddings = OpenAIEmbeddings(model="ignored")
```

---

## Logging

Logs are written to:

```
proxy.log
```

Format:

```
timestamp | IP | x-user | METHOD endpoint | status | latency
```

You can identify:

* Who is using the API
* Which endpoints are used
* Response time
* Errors

---

## Security Best Practices

Recommended for production:

* Run behind **Nginx**
* Enable **HTTPS**
* Allow only required ports (80/443)
* Use firewall:

```bash
ufw allow 80
ufw allow 443
ufw deny 8000
```

Optional improvements:

* Add API key authentication
* Rate limiting
* Per-user quotas

---

## Project Structure

```
.
├── main.py
├── requirements.txt
├── Dockerfile
├── README.md
└── proxy.log
```

---

## Why This Proxy?

* Teammates don’t see OpenAI keys
* Centralized billing control
* Easy monitoring
* Model control from server
* Works with existing LangChain code

---

## Health Test

After deployment:

```
https://your-domain.com/health
```

Should return:

```
{"ok": true}
```

---

## License

Internal / Private use (recommended)
