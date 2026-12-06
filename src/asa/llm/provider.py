"""LLM providers: OpenAI-compatible chat + deterministic fake provider for tests.

R97: transient provider failures (timeout/network/5xx/429) are retried once plus
three retries with a 10s default delay.  Non-retryable 4xx and exhausted retries
surface as ``AsaError('F-320')``.  R98: HTTP 400 context-length errors carry
``detail.reason = CONTEXT_LENGTH_EXCEEDED`` so the session can compress once.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request

from ..core.errors import AsaError

#: Optional model context windows (R98); unknown models fall back to 128k.
MODEL_CONTEXT_WINDOWS = {
    "deepseek-chat": 128_000,
    "deepseek-reasoner": 128_000,
    "deepseek-coder": 128_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4.1": 1_047_576,
    "claude-3-5-sonnet": 200_000,
}
DEFAULT_CONTEXT_WINDOW = 128_000


def context_window_for(model: str | None) -> int:
    if not model:
        return DEFAULT_CONTEXT_WINDOW
    model = str(model).lower()
    for key, value in MODEL_CONTEXT_WINDOWS.items():
        if key in model:
            return value
    return DEFAULT_CONTEXT_WINDOW


def _extract_usage(data: dict) -> dict:
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        return {}
    out = {
        "prompt_tokens": usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
        "completion_tokens": usage.get("completion_tokens") or usage.get("output_tokens") or 0,
        "total_tokens": usage.get("total_tokens") or 0,
    }
    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    if isinstance(details, dict):
        out["reasoning_tokens"] = details.get("reasoning_tokens") or 0
    if usage.get("reasoning_tokens"):
        out["reasoning_tokens"] = usage["reasoning_tokens"]
    if usage.get("cost_usd") is not None:
        out["cost_usd"] = usage["cost_usd"]
    return out


def _http_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read()
        return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except Exception:  # noqa: BLE001
        return ""


def _is_context_error(status: int, body: str) -> bool:
    if status != 400:
        return False
    text = (body or "").lower()
    return any(token in text for token in (
        "context_length_exceeded", "context length", "maximum context",
        "too many tokens", "prompt is too long", "context window",
    ))


class ChatProvider:
    """Minimal OpenAI-compatible chat client (DeepSeek default)."""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com",
                 model: str = "deepseek-chat", timeout: int = 120,
                 *, retries: int = 3, retry_delay: float = 10.0,
                 transport=None, sleeper=None, context_window: int | None = None):
        self.api_key = api_key
        base = base_url.rstrip("/")
        if "api.openai.com" in base and not base.endswith("/v1"):
            base += "/v1"
        self.base_url = base
        self.model = model
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self._transport = transport  # test hook: callable(body) -> dict
        self._sleeper = sleeper or time.sleep
        self.context_window = int(context_window or context_window_for(model))
        self.last_usage: dict = {}
        self.retry_events: list[dict] = []

    # -- transport -------------------------------------------------
    def _http_once(self, body: dict) -> dict:
        if self._transport is not None:
            return self._transport(body)
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def _post(self, body: dict) -> dict:
        """One initial request + up to ``retries`` transient retries (R97.1)."""
        last_error = "unknown"
        for attempt in range(self.retries + 1):
            try:
                data = self._http_once(body)
                self.last_usage = _extract_usage(data)
                return data
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                body_text = _http_error_body(exc)
                if _is_context_error(status, body_text):
                    raise AsaError(
                        "F-320", "provider context window exceeded",
                        {"status": status, "reason": "CONTEXT_LENGTH_EXCEEDED",
                         "retryable": False, "body": body_text[:500]},
                    ) from exc
                retryable = status == 429 or 500 <= status < 600
                last_error = f"HTTP {status}"
                if not retryable:
                    raise AsaError(
                        "F-320", f"provider rejected request: HTTP {status}",
                        {"status": status, "reason": "PROVIDER_4XX", "retryable": False,
                         "body": body_text[:500]},
                    ) from exc
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException,
                json.JSONDecodeError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt >= self.retries:
                break
            self.retry_events.append({"attempt": attempt + 1, "error": last_error,
                                      "delay_s": self.retry_delay})
            self._sleeper(self.retry_delay)
        raise AsaError(
            "F-320", f"provider failed after {self.retries + 1} attempts: {last_error}",
            {"reason": "PROVIDER_EXHAUSTED", "attempts": self.retries + 1,
             "last_error": last_error},
        )

    #: Internal policy names (``standard``) → provider/model effort vocabulary.
    #: DeepSeek/OpenAI-compatible APIs accept none|minimal|low|medium|high|...
    _PROVIDER_EFFORTS = {"standard": "medium", "off": None}

    @classmethod
    def _effort_body(cls, body: dict, effort: str | None) -> dict:
        mapped = cls._PROVIDER_EFFORTS.get(str(effort).lower(), effort)
        if mapped and mapped != "off":
            body["reasoning_effort"] = mapped
        return body

    def _post_effort(self, body: dict, effort: str | None) -> dict:
        """Post, falling back to no ``reasoning_effort`` when the API rejects it."""
        try:
            return self._post(body)
        except AsaError as exc:
            if (exc.detail.get("status") in (400, 422) and "reasoning_effort" in body
                    and exc.detail.get("reason") != "CONTEXT_LENGTH_EXCEEDED"):
                body.pop("reasoning_effort", None)
                data = self._post(body)
                self.last_usage = {**self.last_usage, "unsupported": True, "downgraded": True}
                return data
            raise

    def complete(self, system: str, user: str, temperature: float = 0.0,
                 max_tokens: int = 2000, json_mode: bool = True,
                 effort: str | None = None) -> str:
        if json_mode and "json" not in (system + "\n" + user).lower():
            # DeepSeek/OpenAI JSON mode requires the literal word "json" in the prompt.
            system = system + "\nReturn one json object."
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        self._effort_body(body, effort)
        data = self._post_effort(body, effort)
        return data["choices"][0]["message"]["content"]

    def complete_with_tools(self, messages: list[dict], tools: list[dict], temperature: float = 0.0,
                            max_tokens: int = 2000, effort: str | None = None) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": tools,
            "tool_choice": "auto",
        }
        self._effort_body(body, effort)
        data = self._post_effort(body, effort)
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:  # noqa: BLE001
                args = {}
            calls.append({"id": tc.get("id"), "name": fn.get("name"), "arguments": args})
        return {"content": msg.get("content"), "tool_calls": calls}


class FakeProvider:
    """Deterministic provider for tests.

    ``responses`` maps a role to a list of responses.  A response is either a raw
    JSON string (plain completion) or a dict with ``content``/``tool_calls`` to
    exercise the tool loop.  The role is read from the ``ROLE:`` line of the
    system prompt, exactly like the real prompts.
    """

    #: Fictional reasoning-token usage per effort, so tests can assert accounting.
    REASONING_TOKENS = {"off": 0, "low": 8, "standard": 64, "high": 256}

    def __init__(self, responses: dict[str, list], *, context_window: int = DEFAULT_CONTEXT_WINDOW):
        self.responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[tuple[str, str]] = []
        self.efforts: list[tuple[str, str]] = []
        self.temperatures: list[float] = []
        self.last_usage: dict = {}
        self.context_window = context_window

    @staticmethod
    def _role(system: str) -> str:
        for line in system.splitlines():
            if line.startswith("ROLE:"):
                return line.split(":", 1)[1].strip()
        return "unknown"

    def _next(self, system: str, user: str, effort: str | None, temperature: float):
        role = self._role(system)
        self.calls.append((role, user[:200]))
        self.efforts.append((role, effort or "off"))
        self.temperatures.append(temperature)
        queue = self.responses.get(role) or self.responses.get("default") or []
        if not queue:
            raise RuntimeError(f"no fake response for role {role}")
        resp = queue.pop(0)
        reasoning = self.REASONING_TOKENS.get(effort or "off", 0)
        self.last_usage = {
            "prompt_tokens": max(1, len(system + user) // 4),
            "completion_tokens": max(1, len(str(resp)) // 4),
            "reasoning_tokens": reasoning,
        }
        self.last_usage["total_tokens"] = (
            self.last_usage["prompt_tokens"] + self.last_usage["completion_tokens"])
        return resp

    def complete_with_tools(self, messages: list[dict], tools: list[dict], temperature: float = 0.0,
                            max_tokens: int = 2000, effort: str | None = None) -> dict:
        system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
        user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        resp = self._next(system, user, effort, temperature)
        if isinstance(resp, dict):
            return {"content": resp.get("content"), "tool_calls": resp.get("tool_calls") or []}
        return {"content": resp, "tool_calls": []}

    def complete(self, system: str, user: str, temperature: float = 0.0,
                 max_tokens: int = 2000, json_mode: bool = True, effort: str | None = None) -> str:
        resp = self._next(system, user, effort, temperature)
        return resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)
