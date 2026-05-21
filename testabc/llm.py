from __future__ import annotations

import json
import socket
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol
from urllib import error, request
from urllib.parse import urlparse


Message = dict[str, Any]

RETRYABLE_STATUS_CODES = {429, 500, 502, 503}
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 1.0
DEFAULT_RETRY_MAX_DELAY = 30.0


class LLMError(RuntimeError):
    """Raised when the model API request fails."""


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_delta: Callable[[str], None] | None = None,
    ) -> "AssistantTurn":
        """Return the next assistant turn for the current conversation."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    arguments_json: str = ""

    def as_message_dict(self) -> dict[str, Any]:
        arguments_json = self.arguments_json or json.dumps(
            self.arguments,
            ensure_ascii=False,
        )
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": arguments_json,
            },
        }


@dataclass
class AssistantTurn:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)

    def as_message(self) -> Message:
        message: Message = {
            "role": "assistant",
            "content": self.content or None,
        }
        if self.reasoning_content:
            message["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            message["tool_calls"] = [
                tool_call.as_message_dict() for tool_call in self.tool_calls
            ]
        return message


@dataclass
class OpenAICompatibleClient:
    api_key: str
    model: str
    base_url: str = "https://api.openai.com/v1"
    timeout: int = 60
    temperature: float = 0.2
    debug_http: bool = False
    max_output_tokens: int | None = None
    stream: bool = False
    use_system_proxy: bool = False
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY
    retry_max_delay: float = DEFAULT_RETRY_MAX_DELAY
    cumulative_usage: TokenUsage = field(default_factory=TokenUsage)

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_delta: Callable[[str], None] | None = None,
    ) -> AssistantTurn:
        payload_messages = prepare_messages_for_request(
            messages,
            include_reasoning_content=(
                supports_reasoning_content_input(
                    self.base_url,
                    self.model,
                )
                or messages_contain_reasoning_content(messages)
            ),
        )
        payload = {
            "model": self.model,
            "messages": payload_messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        if self.stream and on_delta is not None:
            payload["stream"] = True
        body = json.dumps(payload).encode("utf-8")
        api_url = normalize_base_url(self.base_url) + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        if self.debug_http:
            print(render_request_debug(api_url, headers, payload), file=sys.stderr)

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                delay = min(
                    self.retry_base_delay * (2 ** (attempt - 1)),
                    self.retry_max_delay,
                )
                if self.debug_http:
                    print(
                        f"[retry] attempt {attempt + 1}/{self.max_retries + 1} "
                        f"after {delay:.1f}s delay",
                        file=sys.stderr,
                    )
                time.sleep(delay)

            api_request = request.Request(
                url=api_url,
                data=body,
                headers=headers,
                method="POST",
            )

            try:
                with open_api_request(
                    api_request,
                    timeout=self.timeout,
                    use_system_proxy=self.use_system_proxy,
                ) as response:
                    if self.stream and on_delta is not None:
                        turn = parse_streaming_response(response, on_delta)
                        self._accumulate_usage(turn.usage)
                        return turn
                    response_data = json.load(response)
            except (TimeoutError, socket.timeout) as exc:
                last_error = exc
                continue
            except error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if self.debug_http:
                    print(render_response_debug(exc.code, detail), file=sys.stderr)
                if exc.code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    last_error = LLMError(format_http_error(exc.code, detail, self.base_url, self.model))
                    continue
                raise LLMError(format_http_error(exc.code, detail, self.base_url, self.model)) from exc
            except error.URLError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    continue
                raise LLMError(f"Could not reach the model API: {exc.reason}") from exc

            # Success — parse the response
            try:
                choice = response_data["choices"][0]
                message = choice["message"]
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMError("Model API response was missing the first choice.") from exc

            content = message.get("content") or ""
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            reasoning_content = message.get("reasoning_content") or ""
            if not isinstance(reasoning_content, str):
                reasoning_content = json.dumps(reasoning_content, ensure_ascii=False)

            tool_calls: list[ToolCall] = []
            for item in message.get("tool_calls", []):
                function = item.get("function", {})
                name = function.get("name", "")
                arguments_json = function.get("arguments") or "{}"
                try:
                    arguments = json.loads(arguments_json)
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"Tool call arguments for '{name}' were not valid JSON: {arguments_json}"
                    ) from exc
                tool_calls.append(
                    ToolCall(
                        id=item.get("id", name or "tool-call"),
                        name=name,
                        arguments=arguments,
                        arguments_json=arguments_json,
                    )
                )

            usage = _extract_usage(response_data)
            turn = AssistantTurn(
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
                finish_reason=choice.get("finish_reason", ""),
                usage=usage,
            )
            self._accumulate_usage(usage)
            return turn

        # All retries exhausted
        if isinstance(last_error, (TimeoutError, socket.timeout)):
            raise LLMError(
                format_timeout_error(self.base_url, self.model, self.timeout)
            ) from last_error
        raise LLMError(f"All {self.max_retries + 1} attempts failed: {last_error}") from last_error

    def _accumulate_usage(self, usage: TokenUsage) -> None:
        self.cumulative_usage.prompt_tokens += usage.prompt_tokens
        self.cumulative_usage.completion_tokens += usage.completion_tokens
        self.cumulative_usage.total_tokens += usage.total_tokens

    def get_cumulative_usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.cumulative_usage.prompt_tokens,
            "completion_tokens": self.cumulative_usage.completion_tokens,
            "total_tokens": self.cumulative_usage.total_tokens,
        }


def _extract_usage(response_data: dict[str, Any]) -> TokenUsage:
    usage_data = response_data.get("usage")
    if not isinstance(usage_data, dict):
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=int(usage_data.get("prompt_tokens", 0)),
        completion_tokens=int(usage_data.get("completion_tokens", 0)),
        total_tokens=int(usage_data.get("total_tokens", 0)),
    )


def supports_reasoning_content_input(base_url: str, model: str) -> bool:
    normalized_base = str(base_url or "").strip().lower()
    normalized_model = str(model or "").strip().lower()
    return "deepseek" in normalized_base or "deepseek" in normalized_model


def prepare_messages_for_request(
    messages: list[Message],
    *,
    include_reasoning_content: bool,
) -> list[Message]:
    prepared: list[Message] = []
    for message in messages:
        normalized = dict(message)
        if include_reasoning_content:
            reasoning_content = normalized.get("reasoning_content")
            if reasoning_content and not isinstance(reasoning_content, str):
                normalized["reasoning_content"] = json.dumps(
                    reasoning_content,
                    ensure_ascii=False,
                )
        else:
            normalized.pop("reasoning_content", None)
        prepared.append(normalized)
    return prepared


def messages_contain_reasoning_content(messages: list[Message]) -> bool:
    for message in messages:
        reasoning_content = message.get("reasoning_content")
        if reasoning_content not in (None, ""):
            return True
    return False


def open_api_request(
    api_request: request.Request,
    *,
    timeout: int,
    use_system_proxy: bool,
) -> Any:
    opener = build_url_opener(use_system_proxy)
    return opener.open(api_request, timeout=timeout)


def build_url_opener(use_system_proxy: bool) -> request.OpenerDirector:
    if use_system_proxy:
        return request.build_opener()
    return request.build_opener(request.ProxyHandler({}))


def parse_streaming_response(
    response: Any,
    on_delta: Callable[[str], None],
) -> AssistantTurn:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_call_parts: dict[int, dict[str, Any]] = {}
    finish_reason = ""

    while True:
        raw_line = response.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue

        data = line[5:].strip()
        if data == "[DONE]":
            break

        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Streaming response contained invalid JSON: {data}") from exc

        choices = chunk.get("choices", [])
        if not choices:
            continue
        choice = choices[0]
        finish_reason = choice.get("finish_reason") or finish_reason
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            continue

        content_delta = delta.get("content")
        if content_delta:
            if not isinstance(content_delta, str):
                content_delta = json.dumps(content_delta, ensure_ascii=False)
            content_parts.append(content_delta)
            on_delta(content_delta)

        reasoning_delta = delta.get("reasoning_content")
        if reasoning_delta:
            if not isinstance(reasoning_delta, str):
                reasoning_delta = json.dumps(reasoning_delta, ensure_ascii=False)
            reasoning_parts.append(reasoning_delta)

        for tool_delta in delta.get("tool_calls", []) or []:
            if not isinstance(tool_delta, dict):
                continue
            index = int(tool_delta.get("index", len(tool_call_parts)))
            state = tool_call_parts.setdefault(
                index,
                {"id": "", "name": "", "arguments": []},
            )
            if tool_delta.get("id"):
                state["id"] = tool_delta["id"]
            function = tool_delta.get("function") or {}
            if isinstance(function, dict):
                if function.get("name"):
                    state["name"] += str(function["name"])
                if function.get("arguments"):
                    state["arguments"].append(str(function["arguments"]))

    tool_calls: list[ToolCall] = []
    for index in sorted(tool_call_parts):
        state = tool_call_parts[index]
        name = str(state.get("name") or "")
        if not name:
            continue
        arguments_json = "".join(state.get("arguments") or []) or "{}"
        try:
            arguments = json.loads(arguments_json)
        except json.JSONDecodeError as exc:
            raise LLMError(
                f"Tool call arguments for '{name}' were not valid JSON: {arguments_json}"
            ) from exc
        tool_calls.append(
            ToolCall(
                id=str(state.get("id") or name or f"tool-call-{index}"),
                name=name,
                arguments=arguments,
                arguments_json=arguments_json,
            )
        )

    return AssistantTurn(
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
    )


def normalize_base_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    parsed = urlparse(stripped)

    if not parsed.scheme or not parsed.netloc:
        raise LLMError(f"Invalid base URL: {base_url}")

    if parsed.netloc.lower() == "api.aipaibox.com" and parsed.path in {"", "/"}:
        return stripped + "/v1"

    return stripped


def render_request_debug(
    api_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> str:
    debug_headers = dict(headers)
    if "Authorization" in debug_headers:
        debug_headers["Authorization"] = redact_authorization(debug_headers["Authorization"])

    return (
        "=== Outgoing Model Request ===\n"
        f"POST {api_url}\n"
        f"Headers: {json.dumps(debug_headers, ensure_ascii=False, indent=2)}\n"
        f"Body:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
        "=== End Request ==="
    )


def render_response_debug(status_code: int, detail: str) -> str:
    return (
        "=== Model Error Response ===\n"
        f"HTTP {status_code}\n"
        f"{detail}\n"
        "=== End Error Response ==="
    )


def redact_authorization(value: str) -> str:
    if value.startswith("Bearer "):
        token = value[7:]
        if len(token) <= 8:
            return "Bearer ***"
        return f"Bearer {token[:4]}...{token[-4:]}"

    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def format_http_error(status_code: int, detail: str, base_url: str, model: str) -> str:
    message = extract_error_message(detail)
    base = normalize_base_url(base_url)
    prefix = f"Model API returned HTTP {status_code}"
    lowered_detail = detail.lower()

    if status_code >= 500 and (
        "socks connect" in lowered_detail
        or "proxyconnect" in lowered_detail
        or "proxy connect" in lowered_detail
    ):
        return (
            f"{prefix}: {message}\n"
            "Diagnosis: the request failed while connecting through a proxy. "
            "Mini OpenClaw ignores Windows/environment proxy settings by default; "
            "if this still appears, the upstream API relay may be using its own proxy. "
            "Check Windows proxy settings, local proxy software, or switch base_url/model route."
        )

    if status_code == 400 and "api key not valid" in message.lower():
        return (
            f"{prefix}: {message}\n"
            f"Diagnosis: the upstream provider rejected the API key for model '{model}'.\n"
            f"Current endpoint: {base}\n"
            "Check: 1) the key is a valid key for this relay platform, "
            "2) there are no extra spaces or quotes in the environment variable, "
            "3) the account/model route is actually enabled."
        )

    if status_code == 401:
        return (
            f"{prefix}: {message}\n"
            f"Diagnosis: authentication failed for endpoint {base}.\n"
            "Check whether the bearer token is missing, expired, or copied incorrectly."
        )

    if status_code == 403:
        return (
            f"{prefix}: {message}\n"
            f"Diagnosis: the account or model route was refused by endpoint {base}.\n"
            "Check whether the account has permission to use this service or whether the platform disabled it."
        )

    return f"{prefix}: {detail}"


def format_timeout_error(base_url: str, model: str, timeout: int) -> str:
    base = normalize_base_url(base_url)
    return (
        f"Model API timed out after {timeout} seconds.\n"
        f"Current endpoint: {base}\n"
        f"Current model: {model}\n"
        "Check: 1) increase `timeout` in .mini_openclaw_config.json or pass --timeout, "
        "2) enable `debug_http` to inspect the exact request body, "
        "3) verify that this relay route supports the selected model."
    )


def extract_error_message(detail: str) -> str:
    try:
        payload = json.loads(detail)
    except json.JSONDecodeError:
        return detail.strip()

    if isinstance(payload, dict):
        error_obj = payload.get("error")
        if isinstance(error_obj, dict):
            message = error_obj.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()

        message = payload.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()

    return detail.strip()
