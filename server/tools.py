"""Tools executed on the server (Open-Meteo + safe local arithmetic)."""

from __future__ import annotations

import ast
import json
import operator
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# Open-Meteo: free tier, no API key (https://open-meteo.com/)
_GEOCODE_BASE = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_BASE = "https://api.open-meteo.com/v1/forecast"
_HTTP_TIMEOUT = float(
    os.environ.get("OPEN_METEO_HTTP_TIMEOUT") or os.environ.get("WEATHER_HTTP_TIMEOUT") or "15"
)

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "get_weather",
        "description": (
            "Current weather for a place: geocodes the name then fetches live conditions from Open-Meteo. "
            "Requires outbound HTTPS."
        ),
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City or place name, e.g. Tokyo"}},
            "required": ["city"],
        },
    },
    {
        "name": "get_time",
        "description": (
            "Current local civil time for a place: geocodes the name, resolves IANA timezone via Open-Meteo, "
            "then formats wall-clock time with Python zoneinfo. Requires outbound HTTPS."
        ),
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City or place name, e.g. Cairo"}},
            "required": ["city"],
        },
    },
    {
        "name": "calculator",
        "description": (
            "Evaluate a numeric arithmetic expression safely (+ − × ÷ // % **, parentheses, unary +/−). "
            "No variables, no function calls, no strings — local AST evaluation only."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Expression, e.g. (2 + 3) * 4 ** 0.5",
                }
            },
            "required": ["expression"],
        },
    },
]


def _http_get_json(url: str, *, timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "chat-local/1.0 (+https://github.com/open-meteo)"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _geocode_first(query: str) -> dict[str, Any]:
    """
    Geocode a place name. On success returns keys: ok, query, lat, lon, place_label.
    On failure returns keys: error, and optional city/query context.
    """
    q = (query or "").strip()
    if not q:
        return {"error": "city is empty"}

    try:
        geo_url = (
            f"{_GEOCODE_BASE}?"
            + urllib.parse.urlencode(
                {
                    "name": q,
                    "count": 5,
                    "language": "en",
                    "format": "json",
                }
            )
        )
        geo = _http_get_json(geo_url, timeout=_HTTP_TIMEOUT)
    except urllib.error.HTTPError as exc:  # noqa: BLE001
        return {"error": f"geocoding HTTP {exc.code}", "query": q}
    except urllib.error.URLError as exc:
        return {"error": f"network error (geocoding): {exc.reason}", "query": q}
    except TimeoutError:
        return {"error": "geocoding request timed out", "query": q}
    except json.JSONDecodeError as exc:
        return {"error": f"invalid geocoding JSON: {exc}", "query": q}

    results = geo.get("results") or []
    if not isinstance(results, list) or not results:
        return {"error": "no matching place found", "query": q}

    top = results[0]
    if not isinstance(top, dict):
        return {"error": "unexpected geocoding response", "query": q}

    lat, lon = top.get("latitude"), top.get("longitude")
    if lat is None or lon is None:
        return {"error": "geocoding result missing coordinates", "query": q}

    resolved = top.get("name") or q
    admin1 = top.get("admin1")
    country = top.get("country")
    label_parts = [str(resolved)]
    if admin1:
        label_parts.append(str(admin1))
    if country:
        label_parts.append(str(country))

    return {
        "ok": True,
        "query": q,
        "lat": float(lat),
        "lon": float(lon),
        "place_label": ", ".join(label_parts),
    }


def _forecast_root(lat: float, lon: float, *, current: str) -> dict[str, Any]:
    """Fetch forecast JSON (must include timezone when timezone=auto)."""
    fc_url = (
        f"{_FORECAST_BASE}?"
        + urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "current": current,
                "timezone": "auto",
            }
        )
    )
    return _http_get_json(fc_url, timeout=_HTTP_TIMEOUT)


def _wmo_weather_label(code: int | None) -> str:
    if code is None:
        return "unknown"
    table: dict[int, str] = {
        0: "clear sky",
        1: "mainly clear",
        2: "partly cloudy",
        3: "overcast",
        45: "fog",
        48: "depositing rime fog",
        51: "light drizzle",
        53: "moderate drizzle",
        55: "dense drizzle",
        56: "light freezing drizzle",
        57: "dense freezing drizzle",
        61: "slight rain",
        63: "moderate rain",
        65: "heavy rain",
        66: "light freezing rain",
        67: "heavy freezing rain",
        71: "slight snow fall",
        73: "moderate snow fall",
        75: "heavy snow fall",
        77: "snow grains",
        80: "slight rain showers",
        81: "moderate rain showers",
        82: "violent rain showers",
        85: "slight snow showers",
        86: "heavy snow showers",
        95: "thunderstorm",
        96: "thunderstorm with slight hail",
        99: "thunderstorm with heavy hail",
    }
    return table.get(code, f"weather code {code}")


def get_weather(city: str) -> Dict[str, Any]:
    g = _geocode_first(city)
    if "error" in g:
        return g

    current_fields = ",".join(
        [
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "weather_code",
            "wind_speed_10m",
            "wind_direction_10m",
            "precipitation",
        ]
    )
    try:
        fc_url = (
            f"{_FORECAST_BASE}?"
            + urllib.parse.urlencode(
                {
                    "latitude": g["lat"],
                    "longitude": g["lon"],
                    "current": current_fields,
                    "wind_speed_unit": "kmh",
                    "timezone": "auto",
                }
            )
        )
        fc = _http_get_json(fc_url, timeout=_HTTP_TIMEOUT)
    except urllib.error.HTTPError as exc:  # noqa: BLE001
        return {
            "error": f"forecast HTTP {exc.code}",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }
    except urllib.error.URLError as exc:
        return {
            "error": f"network error (forecast): {exc.reason}",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }
    except TimeoutError:
        return {
            "error": "forecast request timed out",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }
    except json.JSONDecodeError as exc:
        return {"error": f"invalid forecast JSON: {exc}", "query": g["query"]}

    current = fc.get("current")
    if not isinstance(current, dict):
        return {"error": "forecast missing current block", "resolved_place": g["place_label"]}

    wcode = current.get("weather_code")
    try:
        wcode_int = int(wcode) if wcode is not None else None
    except (TypeError, ValueError):
        wcode_int = None

    return {
        "source": "Open-Meteo",
        "query": g["query"],
        "resolved_place": g["place_label"],
        "latitude": g["lat"],
        "longitude": g["lon"],
        "observation_time": current.get("time"),
        "temperature_c": current.get("temperature_2m"),
        "apparent_temperature_c": current.get("apparent_temperature"),
        "condition": _wmo_weather_label(wcode_int),
        "weather_code": wcode_int,
        "humidity_percent": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "wind_direction_deg": current.get("wind_direction_10m"),
        "precipitation_mm": current.get("precipitation"),
        "timezone": fc.get("timezone"),
        "attribution": "https://open-meteo.com",
    }


def get_time(city: str) -> Dict[str, Any]:
    g = _geocode_first(city)
    if "error" in g:
        return g

    try:
        fc = _forecast_root(g["lat"], g["lon"], current="temperature_2m")
    except urllib.error.HTTPError as exc:  # noqa: BLE001
        return {
            "error": f"forecast HTTP {exc.code}",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }
    except urllib.error.URLError as exc:
        return {
            "error": f"network error (forecast): {exc.reason}",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }
    except TimeoutError:
        return {
            "error": "forecast request timed out",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }
    except json.JSONDecodeError as exc:
        return {"error": f"invalid forecast JSON: {exc}", "query": g["query"]}

    tz_name = fc.get("timezone")
    if not isinstance(tz_name, str) or not tz_name.strip():
        return {
            "error": "forecast response missing IANA timezone",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }

    try:
        zi = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return {
            "error": f"unknown IANA timezone from API: {tz_name!r}",
            "query": g["query"],
            "resolved_place": g["place_label"],
        }

    now_local = datetime.now(zi)
    now_utc = datetime.now(timezone.utc)

    return {
        "source": "Open-Meteo (timezone) + Python zoneinfo",
        "query": g["query"],
        "resolved_place": g["place_label"],
        "latitude": g["lat"],
        "longitude": g["lon"],
        "iana_timezone": tz_name,
        "timezone_abbreviation_api": fc.get("timezone_abbreviation"),
        "local_iso": now_local.isoformat(timespec="seconds"),
        "local_display": now_local.strftime("%Y-%m-%d %H:%M:%S %Z (UTC%z)"),
        "utc_iso": now_utc.isoformat(timespec="seconds"),
        "attribution": "https://open-meteo.com",
    }


def _safe_eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):
            raise ValueError("booleans are not allowed in expressions")
        if isinstance(v, (int, float)):
            return v
        raise ValueError("only numeric constants are allowed")
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -_safe_eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _safe_eval_node(node.operand)
        raise ValueError("unsupported unary operator")
    if isinstance(node, ast.BinOp):
        op_t = type(node.op)
        if op_t not in _BIN_OPS:
            raise ValueError("unsupported binary operator")
        return _BIN_OPS[op_t](_safe_eval_node(node.left), _safe_eval_node(node.right))
    raise ValueError("unsupported expression syntax")


def calculator(expression: str) -> Dict[str, Any]:
    raw = (expression or "").strip()
    if not raw:
        return {"error": "expression is empty"}
    if len(raw) > 800:
        return {"error": "expression too long (max 800 characters)"}

    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError as exc:
        return {"error": f"syntax error: {exc}", "expression": expression}

    try:
        value = _safe_eval_node(tree)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        return {"error": str(exc), "expression": expression}

    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        value_out: int | float = int(value)
    else:
        value_out = value

    return {
        "source": "safe_ast",
        "expression": expression,
        "result": value_out,
    }


ToolFn = Callable[..., Dict[str, Any]]

TOOL_REGISTRY: Dict[str, ToolFn] = {
    "get_weather": get_weather,
    "get_time": get_time,
    "calculator": calculator,
}


def run_tool(name: str, arguments: Any) -> Dict[str, Any]:
    """Dispatch tool by name; always returns a JSON-serializable dict."""
    if name not in TOOL_REGISTRY:
        return {"error": f"unknown tool: {name}"}
    if not isinstance(arguments, dict):
        return {"error": "arguments must be a JSON object"}
    try:
        return TOOL_REGISTRY[name](**arguments)
    except TypeError as exc:
        return {"error": f"invalid arguments for {name}: {exc}"}


def format_tool_result_for_model(tool: str, payload: Dict[str, Any]) -> str:
    """Message body appended after a tool call for the next model turn."""
    return f'Tool "{tool}" returned:\n{json.dumps(payload, ensure_ascii=False)}'
