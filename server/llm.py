"""MLX-LM inference: load model once, generate, stream, and JSON tool detection."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Generator, Iterator, List, Optional, Tuple

from mlx_lm import generate, load, stream_generate

from prompts import build_system_content
from tool_guard import is_tool_use_plausible, last_user_facing_prompt
from tools import format_tool_result_for_model, run_tool

logger = logging.getLogger(__name__)

DEFAULT_MODEL_REPO = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

_model: Any = None
_tokenizer: Any = None
_loaded_repo: Optional[str] = None


def init_model(repo_id: Optional[str] = None) -> None:
    """Load MLX model + tokenizer into process memory (call once at startup)."""
    global _model, _tokenizer, _loaded_repo
    rid = repo_id or os.environ.get("MLX_MODEL_REPO", DEFAULT_MODEL_REPO)
    if _model is not None and _loaded_repo == rid:
        return
    logger.info("Loading MLX model %s …", rid)
    _model, _tokenizer = load(rid)
    _loaded_repo = rid
    logger.info("Model ready: %s", rid)


def get_model() -> Tuple[Any, Any]:
    if _model is None or _tokenizer is None:
        raise RuntimeError("Model not initialized; call init_model() during startup.")
    return _model, _tokenizer


@dataclass
class ToolCallSpec:
    tool: str
    arguments: dict[str, Any]


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def detect_tool_call(text: str) -> Optional[ToolCallSpec]:
    """
    Parse assistant output as a tool JSON object.
    Expected shape: {"tool": "<name>", "arguments": {...}}
    """
    candidate = _strip_code_fence(text)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    tool = data.get("tool")
    args = data.get("arguments")
    if not isinstance(tool, str) or not isinstance(args, dict):
        return None
    return ToolCallSpec(tool=tool, arguments=args)


def apply_chat_template(messages: List[dict[str, str]]) -> str:
    _, tokenizer = get_model()
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )


def generate_response(
    messages: List[dict[str, str]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.2,
) -> str:
    """Single-shot MLX text generation (non-streaming)."""
    model, tokenizer = get_model()
    prompt = apply_chat_template(messages)
    return generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        verbose=False,
    )


def stream_response(
    messages: List[dict[str, str]],
    *,
    max_tokens: int = 768,
    temperature: float = 0.25,
) -> Iterator[str]:
    """Stream decoded text segments from MLX (real token streaming)."""
    model, tokenizer = get_model()
    prompt = apply_chat_template(messages)
    for response in stream_generate(
        model,
        tokenizer,
        prompt,
        max_tokens=max_tokens,
    ):
        if response.text:
            yield response.text


def _with_system(messages: List[dict[str, str]]) -> List[dict[str, str]]:
    system_content = build_system_content()
    if messages and messages[0].get("role") == "system":
        merged = [{**messages[0], "content": messages[0]["content"] + "\n\n" + system_content}]
        return merged + messages[1:]
    return [{"role": "system", "content": system_content}, *messages]


MAX_TOOL_ROUNDS = 4


def run_chat_with_tools(
    conversation: List[dict[str, str]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.2,
) -> Tuple[str, List[dict[str, Any]]]:
    """
    Full tool loop using MLX generate() (no fake streaming).
    Returns (final_assistant_text, trace).
    """
    messages = _with_system(list(conversation))
    trace: List[dict[str, Any]] = []

    for _ in range(MAX_TOOL_ROUNDS):
        raw = generate_response(messages, max_tokens=max_tokens, temperature=temperature)
        trace.append({"stage": "assistant_raw", "text": raw})
        spec = detect_tool_call(raw)
        if spec is None:
            trace.append({"stage": "final", "streaming": False})
            return raw.strip(), trace

        user_q = last_user_facing_prompt(messages)
        if not is_tool_use_plausible(user_q, spec.tool):
            trace.append(
                {
                    "stage": "tool_spurious_rejected",
                    "tool": spec.tool,
                    "user_preview": user_q[:200],
                }
            )
            messages.append({"role": "assistant", "content": raw.strip()})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "You emitted tool JSON, but the user did not ask for that kind of data. "
                        "Do not use any tools. Answer their actual question in clear prose only."
                    ),
                }
            )
            continue

        trace.append({"stage": "tool_call", "tool": spec.tool, "arguments": spec.arguments})
        result = run_tool(spec.tool, spec.arguments)
        trace.append({"stage": "tool_result", "payload": result})

        messages.append({"role": "assistant", "content": raw.strip()})
        messages.append(
            {
                "role": "user",
                "content": format_tool_result_for_model(spec.tool, result),
            }
        )

    # Too many rounds — return last model text
    trace.append({"stage": "aborted_max_tool_rounds"})
    return (
        "I could not finish tool execution within the allowed number of steps.",
        trace,
    )


def stream_final_answer(
    messages: List[dict[str, str]],
    *,
    max_tokens: int = 768,
    temperature: float = 0.25,
) -> Generator[str, None, None]:
    """Stream only the final natural-language answer (after any tool rounds)."""
    yield from stream_response(
        _with_system(messages),
        max_tokens=max_tokens,
        temperature=temperature,
    )


def mlx_stream_chat_turn(
    conversation: List[dict[str, str]],
    *,
    max_tokens: int = 768,
    temperature: float = 0.25,
) -> Generator[tuple[str, Any], None, None]:
    """
    Run MLX `stream_generate` in a tool loop.

    Each assistant turn is fully consumed from MLX first. If the completed text
    is a tool JSON payload, nothing from that turn is relayed as chat text
    (avoids flashing raw JSON). If it is normal language, the same MLX segments
    are replayed as ``("text_delta", segment)`` — one real local inference.

    Yields:
        ("text_delta", str) — token/segment text for the user-visible assistant message
        ("tool_exec", dict) — {tool, arguments, result} after a tool round
    """
    messages = _with_system(list(conversation))

    for _ in range(MAX_TOOL_ROUNDS):
        buffer: list[str] = []
        for segment in stream_response(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            buffer.append(segment)
        full = "".join(buffer)
        spec = detect_tool_call(full)
        if spec is None:
            for segment in buffer:
                yield ("text_delta", segment)
            return

        user_q = last_user_facing_prompt(messages)
        if not is_tool_use_plausible(user_q, spec.tool):
            messages.append({"role": "assistant", "content": full.strip()})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "You emitted tool JSON, but the user did not ask for that kind of data. "
                        "Do not use any tools. Answer their actual question in clear prose only."
                    ),
                }
            )
            continue

        result = run_tool(spec.tool, spec.arguments)
        yield (
            "tool_exec",
            {"tool": spec.tool, "arguments": spec.arguments, "result": result},
        )
        messages.append({"role": "assistant", "content": full.strip()})
        messages.append(
            {
                "role": "user",
                "content": format_tool_result_for_model(spec.tool, result),
            }
        )

    yield (
        "text_delta",
        "Tool loop stopped after the maximum number of internal rounds.",
    )
