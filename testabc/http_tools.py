from __future__ import annotations

import json
import html as html_lib
import re
import time
from http.client import HTTPMessage
from html.parser import HTMLParser
from typing import Any
from urllib import error, parse, request

MAX_RESPONSE_CHARS = 12000
MAX_REQUEST_BODY_BYTES = 5 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 30
ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
RESPONSE_BODY_MODES = {"raw", "text", "json"}


class NoRedirectHandler(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        del req, fp, code, msg, headers, newurl
        return None


def register_http_tool(registry: Any, *, permission: str | None = None) -> list[str]:
    @registry.register(
        name="http_request",
        description=(
            "Send an HTTP/HTTPS request. Supports methods, headers, cookies, "
            "query parameters, JSON body, form body, raw body, timeout, redirects, "
            "and automatic UTF-8/GB18030 decoding."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "description": "HTTP method: GET, POST, PUT, PATCH, DELETE, HEAD, or OPTIONS.",
                    "default": "GET",
                },
                "url": {
                    "type": "string",
                    "description": "Absolute http:// or https:// URL.",
                },
                "headers": {
                    "description": (
                        "Optional request headers. Accepts a plain object, a JSON object string, "
                        "or a list of {name,value} objects."
                    ),
                    "oneOf": [
                        {"type": "object", "additionalProperties": True},
                        {"type": "string"},
                        {"type": "array"},
                    ],
                    "default": {},
                },
                "user_agent": {
                    "type": "string",
                    "description": "Optional User-Agent header override.",
                },
                "browser_preset": {
                    "type": "boolean",
                    "description": "Use common browser-like headers for sites with basic bot checks.",
                    "default": False,
                },
                "cookies": {
                    "description": "Cookie header as a string or an object of cookie name/value pairs.",
                    "oneOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                        },
                    ],
                },
                "query": {
                    "type": "object",
                    "description": "Query parameters appended to the URL.",
                    "additionalProperties": True,
                    "default": {},
                },
                "body": {
                    "type": "string",
                    "description": "Raw request body text. Mutually exclusive with json_body and form_body.",
                },
                "json_body": {
                    "description": "JSON-serializable request body. Sets Content-Type to application/json if absent.",
                },
                "form_body": {
                    "type": "object",
                    "description": "application/x-www-form-urlencoded body.",
                    "additionalProperties": True,
                },
                "timeout_seconds": {
                    "type": "number",
                    "description": "Request timeout in seconds.",
                    "default": DEFAULT_TIMEOUT_SECONDS,
                },
                "follow_redirects": {
                    "type": "boolean",
                    "description": "Whether to follow HTTP redirects.",
                    "default": True,
                },
                "response_encoding": {
                    "type": "string",
                    "description": "auto, utf-8, gbk, gb18030, or another Python codec.",
                    "default": "auto",
                },
                "max_response_chars": {
                    "type": "integer",
                    "description": "Maximum response body characters to return.",
                    "default": MAX_RESPONSE_CHARS,
                },
                "response_body_mode": {
                    "type": "string",
                    "description": "raw returns decoded body, text strips HTML, json parses JSON body.",
                    "default": "raw",
                    "enum": sorted(RESPONSE_BODY_MODES),
                },
                "json_path": {
                    "type": "string",
                    "description": "Optional dot/bracket path used when response_body_mode=json.",
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    )
    def http_request(
        url: str,
        method: str = "GET",
        headers: Any = None,
        user_agent: str | None = None,
        browser_preset: bool = False,
        cookies: dict[str, str] | str | None = None,
        query: dict[str, Any] | None = None,
        body: str | None = None,
        json_body: Any = None,
        form_body: dict[str, Any] | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        follow_redirects: bool = True,
        response_encoding: str = "auto",
        max_response_chars: int = MAX_RESPONSE_CHARS,
        response_body_mode: str = "raw",
        json_path: str | None = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        method = normalize_method(method)
        full_url = build_url(url, query or {})
        request_headers = build_headers(
            headers,
            cookies,
            user_agent=user_agent,
            browser_preset=browser_preset,
        )
        request_body = build_body(
            method=method,
            headers=request_headers,
            body=body,
            json_body=json_body,
            form_body=form_body,
        )
        timeout = normalize_timeout(timeout_seconds)
        req = request.Request(
            full_url,
            data=request_body,
            headers=request_headers,
            method=method,
        )

        try:
            response = open_request(req, timeout=timeout, follow_redirects=follow_redirects)
            with response:
                payload = response.read()
                status_code = response.status
                reason = response.reason
                response_url = response.url
                response_headers = response.headers
        except error.HTTPError as exc:
            payload = exc.read()
            status_code = exc.code
            reason = exc.reason
            response_url = exc.url
            response_headers = exc.headers
        except error.URLError as exc:
            return {
                "ok": False,
                "error": str(exc.reason),
                "url": full_url,
                "method": method,
                "duration_seconds": round(time.monotonic() - started, 3),
            }
        except TimeoutError:
            return {
                "ok": False,
                "error": f"request timed out after {timeout:g} seconds",
                "url": full_url,
                "method": method,
                "duration_seconds": round(time.monotonic() - started, 3),
            }

        decoded = decode_response_body(payload, response_headers, response_encoding)
        body_mode = normalize_response_body_mode(response_body_mode)
        body_for_return, parsed_json = format_response_body(
            decoded,
            mode=body_mode,
            json_path=json_path,
        )
        truncated_body, truncated = truncate_text(body_for_return, max_response_chars)
        result = {
            "ok": 200 <= status_code < 400,
            "status_code": status_code,
            "reason": reason,
            "url": response_url,
            "method": method,
            "headers": dict(response_headers.items()),
            "body": truncated_body,
            "body_mode": body_mode,
            "body_truncated": truncated,
            "body_bytes": len(payload),
            "duration_seconds": round(time.monotonic() - started, 3),
        }
        if parsed_json is not None:
            result["json"] = parsed_json
        return result

    @registry.register(
        name="parse_html",
        description=(
            "Parse HTML into useful structured output. Extract plain text, links, title, "
            "or CSS selector matches when BeautifulSoup is installed."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "html": {"type": "string", "description": "HTML source to parse."},
                "mode": {
                    "type": "string",
                    "description": "text, links, title, or select.",
                    "default": "text",
                    "enum": ["text", "links", "title", "select"],
                },
                "selector": {
                    "type": "string",
                    "description": "CSS selector for mode=select.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum link or selector results.",
                    "default": 50,
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum text/html characters per returned item.",
                    "default": MAX_RESPONSE_CHARS,
                },
            },
            "required": ["html"],
            "additionalProperties": False,
        },
    )
    def parse_html(
        html: str,
        mode: str = "text",
        selector: str | None = None,
        max_results: int = 50,
        max_chars: int = MAX_RESPONSE_CHARS,
    ) -> dict[str, Any]:
        normalized = str(mode or "text").lower()
        limit = max(1, min(int(max_results), 200))
        char_limit = max(0, int(max_chars))
        if normalized == "text":
            text, truncated = truncate_text(extract_html_text(html), char_limit)
            return {"mode": "text", "text": text, "truncated": truncated}
        if normalized == "links":
            return {
                "mode": "links",
                "links": extract_html_links(html, max_results=limit),
            }
        if normalized == "title":
            return {"mode": "title", "title": extract_html_title(html)}
        if normalized == "select":
            if not selector:
                raise ValueError("selector is required when mode=select.")
            return {
                "mode": "select",
                "selector": selector,
                "matches": select_html(html, selector, limit=limit, max_chars=char_limit),
            }
        raise ValueError("mode must be one of: text, links, title, select.")

    @registry.register(
        name="extract_json",
        description=(
            "Extract JSON objects or arrays from text. Use marker for embedded blobs "
            "such as 's-data:' and json_path to pull nested values."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Source text containing JSON."},
                "marker": {
                    "type": "string",
                    "description": "Optional marker before the JSON object or array, e.g. s-data:.",
                },
                "json_path": {
                    "type": "string",
                    "description": "Optional dot/bracket path such as data.items[0].title.",
                },
                "max_candidates": {
                    "type": "integer",
                    "description": "Maximum JSON candidates to return.",
                    "default": 5,
                },
                "html_unescape": {
                    "type": "boolean",
                    "description": "Decode HTML entities before parsing.",
                    "default": True,
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    )
    def extract_json(
        text: str,
        marker: str | None = None,
        json_path: str | None = None,
        max_candidates: int = 5,
        html_unescape: bool = True,
    ) -> dict[str, Any]:
        source = html_lib.unescape(text) if html_unescape else text
        candidates = extract_json_candidates(
            source,
            marker=marker,
            max_candidates=max(1, min(int(max_candidates), 20)),
        )
        results = []
        for candidate in candidates:
            value = candidate["value"]
            selected = get_json_path(value, json_path) if json_path else value
            results.append(
                {
                    "start": candidate["start"],
                    "end": candidate["end"],
                    "value": selected,
                }
            )
        return {
            "marker": marker,
            "json_path": json_path,
            "count": len(results),
            "candidates": results,
        }

    @registry.register(
        name="extract_regex",
        description="Run a regular expression against direct text and return matches/groups.",
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Source text to search."},
                "pattern": {"type": "string", "description": "Python regular expression."},
                "group": {
                    "description": "Optional numeric or named group to return as value.",
                },
                "ignore_case": {"type": "boolean", "default": True},
                "dotall": {"type": "boolean", "default": False},
                "multiline": {"type": "boolean", "default": True},
                "max_results": {"type": "integer", "default": 50},
            },
            "required": ["text", "pattern"],
            "additionalProperties": False,
        },
    )
    def extract_regex(
        text: str,
        pattern: str,
        group: Any = None,
        ignore_case: bool = True,
        dotall: bool = False,
        multiline: bool = True,
        max_results: int = 50,
    ) -> dict[str, Any]:
        flags = 0
        if ignore_case:
            flags |= re.IGNORECASE
        if dotall:
            flags |= re.DOTALL
        if multiline:
            flags |= re.MULTILINE
        compiled = re.compile(pattern, flags)
        limit = max(1, min(int(max_results), 200))
        matches = []
        for match in compiled.finditer(text):
            value = selected_regex_group(match, group)
            matches.append(
                {
                    "match": match.group(0),
                    "value": value,
                    "groups": list(match.groups()),
                    "groupdict": match.groupdict(),
                    "span": list(match.span()),
                }
            )
            if len(matches) >= limit:
                break
        return {
            "pattern": pattern,
            "count": len(matches),
            "truncated": len(matches) >= limit,
            "matches": matches,
        }

    @registry.register(
        name="transform_text",
        description="Convert or format text: html_to_text, html_unescape, url_decode, url_encode, json_pretty.",
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "operation": {
                    "type": "string",
                    "enum": ["html_to_text", "html_unescape", "url_decode", "url_encode", "json_pretty"],
                },
                "max_chars": {"type": "integer", "default": MAX_RESPONSE_CHARS},
            },
            "required": ["text", "operation"],
            "additionalProperties": False,
        },
    )
    def transform_text(
        text: str,
        operation: str,
        max_chars: int = MAX_RESPONSE_CHARS,
    ) -> dict[str, Any]:
        op = str(operation).lower()
        if op == "html_to_text":
            output = extract_html_text(text)
        elif op == "html_unescape":
            output = html_lib.unescape(text)
        elif op == "url_decode":
            output = parse.unquote_plus(text)
        elif op == "url_encode":
            output = parse.quote_plus(text)
        elif op == "json_pretty":
            output = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        else:
            raise ValueError("Unsupported transform operation.")
        truncated_output, truncated = truncate_text(output, int(max_chars))
        return {"operation": op, "text": truncated_output, "truncated": truncated}

    return ["http_request", "parse_html", "extract_json", "extract_regex", "transform_text"]


def normalize_method(method: str) -> str:
    normalized = str(method or "GET").upper()
    if normalized not in ALLOWED_METHODS:
        raise ValueError(f"Unsupported HTTP method: {method}")
    return normalized


def build_url(url: str, query: dict[str, Any]) -> str:
    parts = parse.urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("URL must be an absolute http:// or https:// URL.")
    existing = parse.parse_qsl(parts.query, keep_blank_values=True)
    added = []
    for key, value in query.items():
        if isinstance(value, (list, tuple)):
            added.extend((key, item) for item in value)
        else:
            added.append((key, value))
    encoded_query = parse.urlencode(existing + added, doseq=True)
    return parse.urlunsplit(
        (parts.scheme, parts.netloc, parts.path, encoded_query, parts.fragment)
    )


def build_headers(
    headers: Any,
    cookies: dict[str, str] | str | None,
    *,
    user_agent: str | None = None,
    browser_preset: bool = False,
) -> dict[str, str]:
    result = normalize_headers(headers)
    if cookies:
        if isinstance(cookies, str):
            cookie_header = cookies
        else:
            cookie_header = "; ".join(
                f"{name}={value}" for name, value in cookies.items()
            )
        result.setdefault("Cookie", cookie_header)
    if browser_preset:
        result.setdefault("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
        result.setdefault("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8")
        result.setdefault("Cache-Control", "no-cache")
    if user_agent:
        result["User-Agent"] = user_agent
    elif browser_preset:
        result.setdefault("User-Agent", BROWSER_USER_AGENT)
    else:
        result.setdefault("User-Agent", "MiniOpenClaw/upgrade-tools")
    return result


def normalize_headers(headers: Any) -> dict[str, str]:
    if headers is None or headers == "":
        return {}
    if isinstance(headers, str):
        try:
            decoded = json.loads(headers)
        except json.JSONDecodeError as exc:
            raise ValueError("headers string must be a JSON object.") from exc
        return normalize_headers(decoded)
    if isinstance(headers, list):
        result: dict[str, str] = {}
        for item in headers:
            if isinstance(item, dict):
                name = item.get("name") or item.get("key") or item.get("header")
                value = item.get("value")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                name, value = item
            else:
                raise ValueError("headers list items must be {name,value} objects or pairs.")
            if name:
                result[str(name)] = "" if value is None else str(value)
        return result
    if not isinstance(headers, dict):
        raise ValueError("headers must be an object, JSON object string, or list.")

    result = {}
    for key, value in headers.items():
        if isinstance(value, dict) and "value" in value:
            value = value["value"]
        result[str(key)] = "" if value is None else str(value)
    return result


def build_body(
    *,
    method: str,
    headers: dict[str, str],
    body: str | None,
    json_body: Any,
    form_body: dict[str, Any] | None,
) -> bytes | None:
    provided = [body is not None, json_body is not None, form_body is not None]
    if sum(provided) > 1:
        raise ValueError("Use only one of body, json_body, or form_body.")
    if json_body is not None:
        headers.setdefault("Content-Type", "application/json; charset=utf-8")
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
    elif form_body is not None:
        headers.setdefault(
            "Content-Type",
            "application/x-www-form-urlencoded; charset=utf-8",
        )
        data = parse.urlencode(form_body, doseq=True).encode("utf-8")
    elif body is not None:
        headers.setdefault("Content-Type", "text/plain; charset=utf-8")
        data = str(body).encode("utf-8")
    else:
        return None

    if len(data) > MAX_REQUEST_BODY_BYTES:
        raise ValueError(
            f"Request body is too large; limit is {MAX_REQUEST_BODY_BYTES} bytes."
        )
    if method in {"GET", "HEAD"}:
        raise ValueError(f"{method} requests cannot include a request body.")
    return data


def normalize_timeout(timeout_seconds: float) -> float:
    timeout = float(timeout_seconds)
    if timeout <= 0:
        raise ValueError("timeout_seconds must be greater than zero.")
    return min(timeout, 300.0)


def open_request(
    req: request.Request,
    *,
    timeout: float,
    follow_redirects: bool,
) -> Any:
    if follow_redirects:
        return request.urlopen(req, timeout=timeout)
    opener = request.build_opener(NoRedirectHandler)
    return opener.open(req, timeout=timeout)


def decode_response_body(
    payload: bytes,
    headers: HTTPMessage,
    response_encoding: str,
) -> str:
    if not payload:
        return ""
    if response_encoding and response_encoding.lower() != "auto":
        return payload.decode(response_encoding, errors="replace")

    charset = headers.get_content_charset()
    candidates = [charset, "utf-8", "gb18030", "latin-1"]
    tried: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate.lower() in tried:
            continue
        tried.add(candidate.lower())
        try:
            return payload.decode(candidate)
        except UnicodeDecodeError:
            continue
    return payload.decode("utf-8", errors="replace")


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    limit = max(0, int(max_chars))
    if len(text) <= limit:
        return text, False
    return f"{text[:limit]}\n...[truncated {len(text) - limit} chars]", True


def normalize_response_body_mode(mode: str) -> str:
    normalized = str(mode or "raw").lower()
    if normalized not in RESPONSE_BODY_MODES:
        raise ValueError("response_body_mode must be raw, text, or json.")
    return normalized


def format_response_body(
    body: str,
    *,
    mode: str,
    json_path: str | None = None,
) -> tuple[str, Any | None]:
    if mode == "raw":
        return body, None
    if mode == "text":
        return extract_html_text(body), None

    parsed_value = json.loads(body)
    if json_path:
        parsed_value = get_json_path(parsed_value, json_path)
    return json.dumps(parsed_value, ensure_ascii=False, indent=2), parsed_value


class _TextAndLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.text_parts: list[str] = []
        self.links: list[dict[str, str]] = []
        self.title_parts: list[str] = []
        self.in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript"}:
            self.skip_depth += 1
        if lower == "title":
            self.in_title = True
        if lower == "a":
            attr_map = {name.lower(): value or "" for name, value in attrs}
            href = attr_map.get("href")
            if href:
                self.links.append(
                    {
                        "href": href,
                        "text": "",
                        "title": attr_map.get("title", ""),
                    }
                )

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript"} and self.skip_depth > 0:
            self.skip_depth -= 1
        if lower == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        stripped = data.strip()
        if not stripped:
            return
        self.text_parts.append(stripped)
        if self.in_title:
            self.title_parts.append(stripped)
        if self.links:
            existing = self.links[-1].get("text", "")
            self.links[-1]["text"] = (existing + " " + stripped).strip()


def extract_html_text(html: str) -> str:
    soup = try_make_soup(html)
    if soup is not None:
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return soup.get_text("\n", strip=True)

    parser = _TextAndLinkParser()
    parser.feed(html)
    return "\n".join(parser.text_parts)


def extract_html_links(html: str, *, max_results: int) -> list[dict[str, str]]:
    soup = try_make_soup(html)
    if soup is not None:
        links = []
        for anchor in soup.find_all("a", href=True):
            links.append(
                {
                    "href": str(anchor.get("href", "")),
                    "text": anchor.get_text(" ", strip=True),
                    "title": str(anchor.get("title", "")),
                }
            )
            if len(links) >= max_results:
                break
        return links

    parser = _TextAndLinkParser()
    parser.feed(html)
    return parser.links[:max_results]


def extract_html_title(html: str) -> str:
    soup = try_make_soup(html)
    if soup is not None:
        title = soup.find("title")
        return title.get_text(" ", strip=True) if title else ""

    parser = _TextAndLinkParser()
    parser.feed(html)
    return " ".join(parser.title_parts).strip()


def select_html(
    html: str,
    selector: str,
    *,
    limit: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    soup = try_make_soup(html)
    if soup is None:
        raise ValueError("CSS selector mode requires beautifulsoup4 to be installed.")
    matches = []
    for element in soup.select(selector):
        snippet, truncated = truncate_text(str(element), max_chars)
        matches.append(
            {
                "name": getattr(element, "name", ""),
                "text": element.get_text(" ", strip=True),
                "attrs": dict(getattr(element, "attrs", {})),
                "html": snippet,
                "html_truncated": truncated,
            }
        )
        if len(matches) >= limit:
            break
    return matches


def try_make_soup(html: str) -> Any | None:
    try:
        from bs4 import BeautifulSoup  # type: ignore
    except Exception:
        return None
    return BeautifulSoup(html, "html.parser")


def extract_json_candidates(
    text: str,
    *,
    marker: str | None,
    max_candidates: int,
) -> list[dict[str, Any]]:
    search_starts = []
    if marker:
        marker_index = text.find(marker)
        if marker_index == -1:
            marker_index = text.lower().find(marker.lower())
        if marker_index == -1:
            return []
        start = first_json_start(text, marker_index + len(marker))
        if start != -1:
            search_starts.append(start)
    else:
        search_starts = [idx for idx, char in enumerate(text) if char in "{["]

    candidates = []
    consumed_until = -1
    for start in search_starts:
        if start < consumed_until:
            continue
        extracted = extract_balanced_json_text(text, start)
        if extracted is None:
            continue
        raw, end = extracted
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        candidates.append({"start": start, "end": end, "value": value})
        consumed_until = end
        if len(candidates) >= max_candidates:
            break
    return candidates


def first_json_start(text: str, start_index: int) -> int:
    object_start = text.find("{", start_index)
    array_start = text.find("[", start_index)
    starts = [item for item in (object_start, array_start) if item != -1]
    return min(starts) if starts else -1


def extract_balanced_json_text(text: str, start: int) -> tuple[str, int] | None:
    opening = text[start]
    if opening not in "{[":
        return None
    pairs = {"{": "}", "[": "]"}
    stack = [pairs[opening]]
    in_string = False
    escape = False
    quote = ""
    for index in range(start + 1, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == quote:
                in_string = False
            continue
        if char in {"\"", "'"}:
            in_string = True
            quote = char
            continue
        if char in pairs:
            stack.append(pairs[char])
            continue
        if stack and char == stack[-1]:
            stack.pop()
            if not stack:
                return text[start : index + 1], index + 1
    return None


def get_json_path(value: Any, path: str | None) -> Any:
    if not path:
        return value
    current = value
    for token in parse_json_path(path):
        if isinstance(token, int):
            if not isinstance(current, list):
                raise ValueError(f"JSON path expected a list before index {token}.")
            current = current[token]
        else:
            if not isinstance(current, dict):
                raise ValueError(f"JSON path expected an object before key '{token}'.")
            current = current[token]
    return current


def parse_json_path(path: str) -> list[str | int]:
    tokens: list[str | int] = []
    for part in path.strip().strip(".").split("."):
        if not part:
            continue
        name_match = re.match(r"^[^\[]+", part)
        if name_match:
            tokens.append(name_match.group(0))
        for bracket in re.findall(r"\[([^\]]+)\]", part):
            cleaned = bracket.strip().strip("\"'")
            if cleaned.isdigit():
                tokens.append(int(cleaned))
            else:
                tokens.append(cleaned)
    return tokens


def selected_regex_group(match: re.Match[str], group: Any) -> str:
    if group is None:
        return match.group(0)
    if isinstance(group, int) or (isinstance(group, str) and group.isdigit()):
        return match.group(int(group))
    return match.group(str(group))
