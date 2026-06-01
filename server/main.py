"""FastAPI entrypoint: MLX chat, tool loop, and AI SDK–compatible UI streams."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Iterable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

import llm
from llm import mlx_stream_chat_turn, run_chat_with_tools

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _ui_message_to_text(msg: dict[str, Any]) -> str:
    """Flatten AI SDK UIMessage `parts` into a single string for the MLX template."""
    parts: Iterable[dict[str, Any]] = msg.get("parts") or []
    blocks: list[str] = []
    for part in parts:
        ptype = part.get("type")
        if ptype == "text":
            blocks.append(str(part.get("text", "")))
        elif isinstance(ptype, str) and ptype.startswith("tool-"):
            tool_name = ptype.removeprefix("tool-")
            inp = part.get("input")
            out = part.get("output")
            blocks.append(
                f'[tool:{tool_name} args={json.dumps(inp, ensure_ascii=False)} '
                f"result={json.dumps(out, ensure_ascii=False)}]"
            )
        elif ptype == "dynamic-tool":
            blocks.append(
                f'[dynamic-tool:{part.get("toolName")} '
                f'args={json.dumps(part.get("input"), ensure_ascii=False)} '
                f"result={json.dumps(part.get('output'), ensure_ascii=False)}]"
            )
    return "\n".join(b for b in blocks if b).strip()


def ui_messages_to_conversation(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert client UIMessages to simple role/content pairs for MLX."""
    conversation: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        text = _ui_message_to_text(msg)
        if not text:
            continue
        conversation.append({"role": str(role), "content": text})
    return conversation


class ChatRequest(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)


class StreamChatRequest(ChatRequest):
    """Body sent by AI SDK `DefaultChatTransport` (extra fields ignored except these)."""

    id: str | None = None
    messageId: str | None = None
    trigger: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        llm.init_model()
    except Exception as exc:  # noqa: BLE001 — surface during dev
        logger.exception("MLX model failed to load: %s", exc)
        raise
    yield


app = FastAPI(title="MLX Local Chat", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    repo = llm._loaded_repo  # noqa: SLF001 — intentional status probe
    return {"status": "ok", "mlx_model": repo or "not_loaded"}


@app.post("/chat")
def chat(req: ChatRequest) -> JSONResponse:
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must be non-empty")
    conversation = ui_messages_to_conversation(req.messages)
    if not conversation:
        raise HTTPException(status_code=400, detail="no user/assistant text found")
    try:
        reply, trace = run_chat_with_tools(conversation)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return JSONResponse({"reply": reply, "trace": trace})


@app.post("/chat/stream")
async def chat_stream(req: StreamChatRequest) -> StreamingResponse:
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must be non-empty")
    conversation = ui_messages_to_conversation(req.messages)
    if not conversation:
        raise HTTPException(status_code=400, detail="no user/assistant text found")

    message_id = req.messageId or str(uuid.uuid4())
    active_text_id: str | None = None

    async def event_stream() -> AsyncIterator[str]:
        try:
            yield _sse_line({"type": "start", "messageId": message_id})
            text_started = False

            def ensure_text_start() -> str:
                nonlocal text_started, active_text_id
                if text_started:
                    return ""
                text_started = True
                active_text_id = f"text-{uuid.uuid4().hex[:10]}"
                return _sse_line({"type": "text-start", "id": active_text_id})

            for kind, payload in _sync_iter_mlx_stream(conversation):
                if kind == "text_delta":
                    if not text_started:
                        yield ensure_text_start()
                    assert active_text_id is not None
                    yield _sse_line(
                        {"type": "text-delta", "id": active_text_id, "delta": str(payload)}
                    )
                elif kind == "tool_exec":
                    if text_started and active_text_id is not None:
                        yield _sse_line({"type": "text-end", "id": active_text_id})
                        text_started = False
                        active_text_id = None
                    ev: dict[str, Any] = payload
                    tool = str(ev["tool"])
                    call_id = f"call_{uuid.uuid4().hex[:12]}"
                    yield _sse_line(
                        {
                            "type": "tool-input-start",
                            "toolCallId": call_id,
                            "toolName": tool,
                            "dynamic": False,
                        }
                    )
                    yield _sse_line(
                        {
                            "type": "tool-input-available",
                            "toolCallId": call_id,
                            "toolName": tool,
                            "input": ev.get("arguments"),
                            "providerExecuted": True,
                        }
                    )
                    yield _sse_line(
                        {
                            "type": "tool-output-available",
                            "toolCallId": call_id,
                            "output": ev.get("result"),
                            "providerExecuted": True,
                        }
                    )

            if text_started and active_text_id is not None:
                yield _sse_line({"type": "text-end", "id": active_text_id})
            yield _sse_line({"type": "finish", "finishReason": "stop"})
            yield "data: [DONE]\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Stream failed")
            yield _sse_line({"type": "error", "errorText": str(exc)})
            yield "data: [DONE]\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "X-Vercel-AI-UI-Message-Stream": "v1",
    }
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


def _sync_iter_mlx_stream(
    conversation: list[dict[str, str]],
) -> Iterable[tuple[str, Any]]:
    """Bridge synchronous MLX generator to async stream consumer."""
    for kind, payload in mlx_stream_chat_turn(conversation):
        yield kind, payload
