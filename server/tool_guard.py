"""Heuristic checks so tiny models cannot spam tools on unrelated questions."""

from __future__ import annotations

import re
from typing import List


def last_user_facing_prompt(messages: List[dict[str, str]]) -> str:
    """
    Last `user` message that is not an injected tool-result line from our backend.
    """
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        c = (m.get("content") or "").strip()
        if c.startswith('Tool "') and "returned:" in c:
            continue
        return c
    return ""


def is_tool_use_plausible(user_text: str, tool: str) -> bool:
    """Return True only when the user's words reasonably justify this tool."""
    t = user_text.lower()

    if tool == "get_weather":
        if "°" in t or "°f" in t or "°c" in t:
            return True
        return bool(
            re.search(
                r"\b(weather|forecast|rain|rainy|raining|snow|snowing|humidity|humid|"
                r"windy|winds|sunny|cloudy|clouds|storm|celsius|fahrenheit|temperature|"
                r"umbrella|outside\s+today|hot\s+or\s+cold)\b",
                t,
            )
        )

    if tool == "get_time":
        return bool(
            re.search(
                r"\b(what\s+time|current\s+time|time\s+in|time\s+at|timezone|clock|"
                r"date\s+and\s+time|what\s+day|utc)\b",
                t,
            )
        )

    if tool == "calculator":
        if not re.search(r"\d", t):
            return False
        if any(k in t for k in ("calculate", "compute", "evaluate", "eval", "math")):
            return True
        if re.search(r"\d\s*[\+\-\*\/×÷]\s*\d", t):
            return True
        return bool(re.search(r"\d[\+\-\*\/×÷]\d", t))

    return False
