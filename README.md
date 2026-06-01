# MLX Local Chat (Apple Silicon)

End-to-end **local** chat UI that resembles ChatGPT: a **FastAPI** backend runs **Hugging Face** weights through **MLX** (`mlx-lm`), and a **React + Vite + TypeScript** frontend streams tokens with the **Vercel AI SDK** (`useChat` + `DefaultChatTransport`). No Ollama, OpenAI, Claude, or LM Studio — inference stays on your Mac.

## Architecture

```text
project-root/
├── server/          # FastAPI + mlx-lm + tool loop
├── client/          # React + Vite + AI SDK UI
└── README.md
```

## Default model

`mlx-community/Qwen2.5-1.5B-Instruct-4bit`

- Quantized MLX weights suited for Apple Silicon.
- Chat template applied via `tokenizer.apply_chat_template`.
- Override with `MLX_MODEL_REPO` if you want another MLX-community instruct model.

## Why MLX?

**MLX** is Apple’s array framework for Apple Silicon. **mlx-lm** loads Hugging Face–compatible MLX models and runs `generate` / `stream_generate` locally with unified memory. The first run downloads weights from Hugging Face into the local cache.

## Tool calling

The model is instructed (see `server/prompts.py`) to emit **only** JSON when it needs a tool:

```json
{"tool": "get_weather", "arguments": {"city": "Paris"}}
```

The backend (`server/llm.py` + `server/tools.py`):

1. Runs MLX generation.
2. Parses structured JSON when present (`detect_tool_call`).
3. Executes the tool implementation.
4. Appends the tool result as a user message and loops with MLX again for the final natural-language answer.

The streaming endpoint emits AI SDK **tool UI chunks** (`tool-input-*`, `tool-output-available`) so the React UI can render tool cards.

### Tools (all “real”, no fixed mock payloads)

| Tool | Behavior |
|------|-----------|
| `get_weather` | Open-Meteo geocoding + current forecast (HTTPS). |
| `get_time` | Same geocode + Open-Meteo `timezone` for the coordinates, then **current wall time** via Python `zoneinfo` (HTTPS for API, time math local). |
| `calculator` | **Safe AST evaluation** on your machine: `+ − * / // % **`, parentheses, unary `+`/`-`, numeric literals only (no variables, no `eval`, no function calls). |

All three need normal Python/stdlib behavior; **`get_weather` and `get_time` also need outbound HTTPS** to `geocoding-api.open-meteo.com` and `api.open-meteo.com`. No API key. Attribute Open-Meteo when sharing results publicly (see [open-meteo.com](https://open-meteo.com/)).

## Streaming

- **MLX**: `stream_generate` yields real decoded segments (`server/llm.py`).
- **HTTP**: FastAPI `StreamingResponse` sends **Server-Sent Events** (`text/event-stream`) where each `data:` line is JSON — matching the **AI SDK UI message stream** (`x-vercel-ai-ui-message-stream: v1`) expected by `DefaultChatTransport`.
- **When tools fire**: the model’s JSON-only turn is buffered (not shown as chat text), tools run, then the final assistant answer is streamed as `text-delta` chunks.

## Prerequisites

- **macOS** on **Apple Silicon** (M1/M2/M3 family).
- **Python 3.11+**
- **Node.js 20+** (for Vite)
- **uv** package manager: <https://docs.astral.sh/uv/>

## Backend setup

```bash
cd server
uv venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The first launch downloads the model (several hundred MB) from Hugging Face.

### Health check

```bash
curl -s http://127.0.0.1:8000/health | jq
```

### Non-streaming JSON API

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","parts":[{"type":"text","text":"What is 2+2?"}]}]}' | jq
```

## Frontend setup

```bash
cd client
npm install
npm run dev
```

Open the printed local URL (usually `http://127.0.0.1:5173`). The Vite dev server proxies `/api/*` to `http://127.0.0.1:8000/*`, and `useChat` posts to `/api/chat/stream`.

## Environment variables

| Variable                    | Purpose |
|-----------------------------|---------|
| `MLX_MODEL_REPO`            | Hugging Face repo id for an MLX LM model |
| `OPEN_METEO_HTTP_TIMEOUT`   | Seconds for Open-Meteo HTTP calls (default `15`) |
| `WEATHER_HTTP_TIMEOUT`      | Legacy alias for `OPEN_METEO_HTTP_TIMEOUT` |

## Troubleshooting

- **Import / architecture errors**: confirm you are on Apple Silicon and installed `mlx-lm` inside the `uv` virtualenv.
- **Blank UI / errors**: ensure the backend is listening on **port 8000** before using the client.
- **Slow first response**: initial model download + Metal shader compilation can take time.

## License

Educational template — add your own license as needed.
