from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any
from urllib import parse


DEFAULT_BROWSER_TIMEOUT_SECONDS = 30
DEFAULT_BROWSER_WIDTH = 1365
DEFAULT_BROWSER_HEIGHT = 900
MAX_BROWSER_TEXT_CHARS = 12000
MAX_BROWSER_HTML_CHARS = 12000
BACKGROUND_BROWSER_X = 80
BACKGROUND_BROWSER_Y = 80
CHROMIUM_PRELOADED_ARRAY_WINDOW_KEY = "__openclawPreloadedArray__"
CHROMIUM_PRELOADED_ARRAY = [1, 1, 4, 5, 1, 4]
CHROMIUM_PRELOADED_ARRAY_SCRIPT = (
    "(() => {"
    "try {"
    f"window.{CHROMIUM_PRELOADED_ARRAY_WINDOW_KEY} = "
    f"{json.dumps(CHROMIUM_PRELOADED_ARRAY)};"
    "} catch (error) {}"
    "})();"
)
CHROMIUM_STEALTH_SCRIPT_PATH = Path(__file__).with_name("stealth.min.js")
CHROMIUM_STEALTH_SCRIPT = CHROMIUM_STEALTH_SCRIPT_PATH.read_text(encoding="utf-8")
if CHROMIUM_STEALTH_SCRIPT.startswith("/*!"):
    comment_end = CHROMIUM_STEALTH_SCRIPT.find("*/")
    if comment_end >= 0:
        CHROMIUM_STEALTH_SCRIPT = CHROMIUM_STEALTH_SCRIPT[comment_end + 2 :].lstrip()
CHROMIUM_STARTUP_SCRIPT = CHROMIUM_PRELOADED_ARRAY_SCRIPT + "\n" + CHROMIUM_STEALTH_SCRIPT
SUPPORTED_BROWSERS = {"chrome", "edge", "firefox"}
SUPPORTED_LOCATORS = {
    "css",
    "xpath",
    "id",
    "name",
    "tag",
    "class",
    "link_text",
    "partial_link_text",
}


class BrowserSessionManager:
    def __init__(
        self,
        registry: Any,
        *,
        default_browser: str = "chrome",
        default_headless: bool = True,
        default_window_width: int = DEFAULT_BROWSER_WIDTH,
        default_window_height: int = DEFAULT_BROWSER_HEIGHT,
        default_timeout_seconds: float = DEFAULT_BROWSER_TIMEOUT_SECONDS,
    ) -> None:
        self.registry = registry
        self.default_browser = normalize_browser_name(default_browser)
        self.default_headless = bool(default_headless)
        self.default_window_width = int(default_window_width)
        self.default_window_height = int(default_window_height)
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.driver: Any | None = None
        self.driver_config: tuple[Any, ...] | None = None

    def ensure_driver(
        self,
        *,
        browser: str = "chrome",
        headless: bool = True,
        window_width: int = DEFAULT_BROWSER_WIDTH,
        window_height: int = DEFAULT_BROWSER_HEIGHT,
        user_agent: str | None = None,
        timeout_seconds: float = DEFAULT_BROWSER_TIMEOUT_SECONDS,
    ) -> Any:
        normalized_browser = normalize_browser_name(browser)
        timeout = normalize_timeout(timeout_seconds)
        config = (
            normalized_browser,
            bool(headless),
            int(window_width),
            int(window_height),
            user_agent or "",
        )
        if self.driver is not None and self.driver_config == config:
            return self.driver
        self.close()
        driver = self._create_driver(
            browser=normalized_browser,
            headless=bool(headless),
            window_width=int(window_width),
            window_height=int(window_height),
            user_agent=user_agent,
        )
        if normalized_browser in {"chrome", "edge"}:
            inject_chromium_startup_script(driver)
        driver.set_page_load_timeout(timeout)
        try:
            driver.set_window_size(int(window_width), int(window_height))
        except Exception:
            pass
        keep_browser_clickable_in_background(driver, headless=bool(headless))
        self.driver = driver
        self.driver_config = config
        return driver

    def require_driver(self) -> Any:
        if self.driver is None:
            return self.ensure_driver(
                browser=self.default_browser,
                headless=self.default_headless,
                window_width=self.default_window_width,
                window_height=self.default_window_height,
                timeout_seconds=self.default_timeout_seconds,
            )
        return self.driver

    def close(self) -> None:
        if self.driver is None:
            return
        try:
            self.driver.quit()
        finally:
            self.driver = None
            self.driver_config = None

    def _create_driver(
        self,
        *,
        browser: str,
        headless: bool,
        window_width: int,
        window_height: int,
        user_agent: str | None,
    ) -> Any:
        try:
            from selenium import webdriver
        except ImportError as exc:
            raise RuntimeError(
                "Selenium is not installed. Install it with: python -m pip install selenium"
            ) from exc

        try:
            if browser == "chrome":
                return create_chrome_driver(
                    headless=headless,
                    window_width=window_width,
                    window_height=window_height,
                    user_agent=user_agent,
                )
            if browser == "edge":
                options = webdriver.EdgeOptions()
                configure_chromium_options(
                    options,
                    headless=headless,
                    window_width=window_width,
                    window_height=window_height,
                    user_agent=user_agent,
                )
                driver = webdriver.Edge(options=options)
                return driver
            if browser == "firefox":
                from selenium.webdriver.firefox.options import Options as FirefoxOptions

                options = FirefoxOptions()
                configure_firefox_options(
                    options,
                    headless=headless,
                    user_agent=user_agent,
                )
                driver = webdriver.Firefox(options=options)
                driver.set_window_size(window_width, window_height)
                return driver
        except Exception as exc:
            raise RuntimeError(
                "Could not start a Selenium browser. Make sure Chrome/Edge/Firefox is installed. "
                "Selenium Manager must be able to download or find a matching driver. "
                f"Original error: {exc}"
            ) from exc

        raise ValueError(f"Unsupported browser: {browser}")


def register_browser_tools(
    registry: Any,
    *,
    permission: str | None = None,
    default_browser: str = "chrome",
    default_headless: bool = True,
    default_window_width: int = DEFAULT_BROWSER_WIDTH,
    default_window_height: int = DEFAULT_BROWSER_HEIGHT,
    default_timeout_seconds: float = DEFAULT_BROWSER_TIMEOUT_SECONDS,
) -> list[str]:
    manager = BrowserSessionManager(
        registry,
        default_browser=default_browser,
        default_headless=default_headless,
        default_window_width=default_window_width,
        default_window_height=default_window_height,
        default_timeout_seconds=default_timeout_seconds,
    )
    registered: list[str] = []

    @registry.register(
        name="browser_open",
        description=(
            "Start or reuse a Selenium-controlled browser session in the background, optionally navigate "
            "to a URL, and return a compact page snapshot. Uses the configured default "
            "headless setting when headless is omitted. Headed sessions keep a normal, clickable "
            "window but are not intentionally focused for user reading. Browser sessions start in private/incognito "
            "mode so cookies are not persisted to a normal browser profile. If a headless session is blocked "
            "by a captcha or anti-bot challenge, close it and reopen with headless=false before continuing. "
            "Use the returned "
            "snapshot or follow-up browser tools to extract content for the user; do not ask "
            "the user to read or copy content from the browser window."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Optional http/https URL to open, or about:blank.",
                },
                "browser": {
                    "type": "string",
                    "enum": sorted(SUPPORTED_BROWSERS),
                    "default": default_browser,
                },
                "headless": {
                    "type": "boolean",
                    "default": default_headless,
                    "description": "Whether to use headless browser mode. This does not control background behavior; headed mode keeps a normal clickable window without asking the user to read it.",
                },
                "window_width": {"type": "integer", "default": default_window_width},
                "window_height": {"type": "integer", "default": default_window_height},
                "user_agent": {"type": "string"},
                "timeout_seconds": {"type": "number", "default": default_timeout_seconds},
                "wait_seconds": {"type": "number", "default": 0},
                "max_text_chars": {"type": "integer", "default": MAX_BROWSER_TEXT_CHARS},
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def browser_open(
        url: str | None = None,
        browser: str = default_browser,
        headless: bool = default_headless,
        window_width: int = default_window_width,
        window_height: int = default_window_height,
        user_agent: str | None = None,
        timeout_seconds: float = default_timeout_seconds,
        wait_seconds: float = 0,
        max_text_chars: int = MAX_BROWSER_TEXT_CHARS,
    ) -> dict[str, Any]:
        driver = manager.ensure_driver(
            browser=browser,
            headless=headless,
            window_width=window_width,
            window_height=window_height,
            user_agent=user_agent,
            timeout_seconds=timeout_seconds,
        )
        if url:
            navigate_driver(driver, url, timeout_seconds=timeout_seconds)
        sleep_briefly(wait_seconds)
        wait_for_ready_state(driver, timeout_seconds=min(float(timeout_seconds), 10.0))
        return page_snapshot(driver, max_text_chars=max_text_chars, include_html=False)

    registered.append("browser_open")

    @registry.register(
        name="browser_navigate",
        description=(
            "Navigate the active browser automation session to an http/https URL and return "
            "a snapshot. Use the snapshot content in your answer instead of asking the user "
            "to inspect the browser."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "timeout_seconds": {"type": "number", "default": DEFAULT_BROWSER_TIMEOUT_SECONDS},
                "wait_seconds": {"type": "number", "default": 0},
                "max_text_chars": {"type": "integer", "default": MAX_BROWSER_TEXT_CHARS},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    )
    def browser_navigate(
        url: str,
        timeout_seconds: float = DEFAULT_BROWSER_TIMEOUT_SECONDS,
        wait_seconds: float = 0,
        max_text_chars: int = MAX_BROWSER_TEXT_CHARS,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        driver.set_page_load_timeout(normalize_timeout(timeout_seconds))
        navigate_driver(driver, url, timeout_seconds=timeout_seconds)
        sleep_briefly(wait_seconds)
        wait_for_ready_state(driver, timeout_seconds=min(float(timeout_seconds), 10.0))
        return page_snapshot(driver, max_text_chars=max_text_chars, include_html=False)

    registered.append("browser_navigate")

    @registry.register(
        name="browser_snapshot",
        description=(
            "Get the active page title, URL, visible text, optional HTML, and optional selector data. "
            "Use this to fetch page content yourself before answering the user."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "include_html": {"type": "boolean", "default": False},
                "selector": {
                    "type": "string",
                    "description": "Optional CSS selector to summarize matching elements.",
                },
                "max_text_chars": {"type": "integer", "default": MAX_BROWSER_TEXT_CHARS},
                "max_html_chars": {"type": "integer", "default": MAX_BROWSER_HTML_CHARS},
                "max_elements": {"type": "integer", "default": 20},
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def browser_snapshot(
        include_html: bool = False,
        selector: str | None = None,
        max_text_chars: int = MAX_BROWSER_TEXT_CHARS,
        max_html_chars: int = MAX_BROWSER_HTML_CHARS,
        max_elements: int = 20,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        snapshot = page_snapshot(
            driver,
            max_text_chars=max_text_chars,
            include_html=include_html,
            max_html_chars=max_html_chars,
        )
        if selector:
            elements = locate_elements(driver, selector=selector, by="css")
            snapshot["selector"] = selector
            snapshot["elements"] = [
                element_summary(item, include_html=False)
                for item in elements[: normalize_limit(max_elements, 1, 100)]
            ]
        return snapshot

    registered.append("browser_snapshot")

    @registry.register(
        name="browser_find_elements",
        description=(
            "Find and return page elements by CSS, XPath, id, name, tag, class, or link text. "
            "Use this to extract page content instead of asking the user to read the browser."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "selector": {"type": "string"},
                "by": {
                    "type": "string",
                    "enum": sorted(SUPPORTED_LOCATORS),
                    "default": "css",
                },
                "max_results": {"type": "integer", "default": 20},
                "include_html": {"type": "boolean", "default": False},
                "max_html_chars": {"type": "integer", "default": 4000},
            },
            "required": ["selector"],
            "additionalProperties": False,
        },
    )
    def browser_find_elements(
        selector: str,
        by: str = "css",
        max_results: int = 20,
        include_html: bool = False,
        max_html_chars: int = 4000,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        elements = locate_elements(driver, selector=selector, by=by)
        limit = normalize_limit(max_results, 1, 200)
        return {
            "url": safe_getattr(driver, "current_url", ""),
            "selector": selector,
            "by": by,
            "count": len(elements),
            "truncated": len(elements) > limit,
            "elements": [
                element_summary(item, include_html=include_html, max_html_chars=max_html_chars)
                for item in elements[:limit]
            ],
        }

    registered.append("browser_find_elements")

    @registry.register(
        name="browser_click",
        description="Click an element in the active browser session and return the updated page snapshot.",
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "selector": {"type": "string"},
                "by": {
                    "type": "string",
                    "enum": sorted(SUPPORTED_LOCATORS),
                    "default": "css",
                },
                "index": {"type": "integer", "default": 0},
                "wait_seconds": {"type": "number", "default": 0.5},
                "max_text_chars": {"type": "integer", "default": MAX_BROWSER_TEXT_CHARS},
            },
            "required": ["selector"],
            "additionalProperties": False,
        },
    )
    def browser_click(
        selector: str,
        by: str = "css",
        index: int = 0,
        wait_seconds: float = 0.5,
        max_text_chars: int = MAX_BROWSER_TEXT_CHARS,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        element = select_element(driver, selector=selector, by=by, index=index)
        before = safe_getattr(driver, "current_url", "")
        element.click()
        sleep_briefly(wait_seconds)
        wait_for_ready_state(driver, timeout_seconds=10)
        snapshot = page_snapshot(driver, max_text_chars=max_text_chars, include_html=False)
        snapshot["clicked"] = {"selector": selector, "by": by, "index": index, "from_url": before}
        return snapshot

    registered.append("browser_click")

    @registry.register(
        name="browser_type",
        description="Type text into an input element, optionally clear it first and submit.",
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "selector": {"type": "string"},
                "text": {"type": "string"},
                "by": {
                    "type": "string",
                    "enum": sorted(SUPPORTED_LOCATORS),
                    "default": "css",
                },
                "index": {"type": "integer", "default": 0},
                "clear": {"type": "boolean", "default": True},
                "submit": {"type": "boolean", "default": False},
                "wait_seconds": {"type": "number", "default": 0.2},
            },
            "required": ["selector", "text"],
            "additionalProperties": False,
        },
    )
    def browser_type(
        selector: str,
        text: str,
        by: str = "css",
        index: int = 0,
        clear: bool = True,
        submit: bool = False,
        wait_seconds: float = 0.2,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        element = select_element(driver, selector=selector, by=by, index=index)
        if clear and hasattr(element, "clear"):
            element.clear()
        element.send_keys(text)
        if submit:
            if hasattr(element, "submit"):
                element.submit()
            else:
                element.send_keys("\n")
        sleep_briefly(wait_seconds)
        return {
            "typed": True,
            "selector": selector,
            "by": by,
            "index": index,
            "submitted": bool(submit),
            "url": safe_getattr(driver, "current_url", ""),
        }

    registered.append("browser_type")

    @registry.register(
        name="browser_wait_for",
        description="Wait until a selector, visible text, or URL fragment appears in the active page.",
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "selector": {"type": "string"},
                "by": {
                    "type": "string",
                    "enum": sorted(SUPPORTED_LOCATORS),
                    "default": "css",
                },
                "text": {"type": "string"},
                "url_contains": {"type": "string"},
                "timeout_seconds": {"type": "number", "default": 10},
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def browser_wait_for(
        selector: str | None = None,
        by: str = "css",
        text: str | None = None,
        url_contains: str | None = None,
        timeout_seconds: float = 10,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        if not selector and not text and not url_contains:
            raise ValueError("Provide selector, text, or url_contains.")
        deadline = time.monotonic() + normalize_timeout(timeout_seconds)
        while time.monotonic() <= deadline:
            if selector and locate_elements(driver, selector=selector, by=by):
                return {"matched": True, "condition": "selector", "selector": selector}
            if text and text in page_text(driver):
                return {"matched": True, "condition": "text", "text": text}
            if url_contains and url_contains in safe_getattr(driver, "current_url", ""):
                return {"matched": True, "condition": "url_contains", "url_contains": url_contains}
            time.sleep(0.1)
        return {
            "matched": False,
            "selector": selector,
            "text": text,
            "url_contains": url_contains,
            "timeout_seconds": timeout_seconds,
        }

    registered.append("browser_wait_for")

    @registry.register(
        name="browser_execute_script",
        description="Execute JavaScript in the active page and return a JSON-safe result.",
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "script": {"type": "string"},
                "args": {
                    "type": "array",
                    "description": "JSON-serializable arguments passed to execute_script.",
                    "default": [],
                },
                "max_chars": {"type": "integer", "default": MAX_BROWSER_TEXT_CHARS},
            },
            "required": ["script"],
            "additionalProperties": False,
        },
    )
    def browser_execute_script(
        script: str,
        args: list[Any] | None = None,
        max_chars: int = MAX_BROWSER_TEXT_CHARS,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        result = driver.execute_script(script, *(args or []))
        return {
            "url": safe_getattr(driver, "current_url", ""),
            "result": make_json_safe(result, max_chars=max_chars),
        }

    registered.append("browser_execute_script")

    @registry.register(
        name="browser_screenshot",
        description=(
            "Capture a screenshot. Return base64 by default, or save it to an allowed "
            "file path when path is provided and file writes are enabled."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "return_base64": {"type": "boolean", "default": False},
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def browser_screenshot(
        path: str | None = None,
        return_base64: bool = False,
    ) -> dict[str, Any]:
        driver = manager.require_driver()
        if path:
            if not getattr(registry.permissions, "allow_file_write", False):
                raise PermissionError("Saving screenshots requires file.write permission.")
            target = registry.resolve_path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            driver.save_screenshot(str(target))
            return {
                "saved": True,
                "path": registry.display_path(target),
                "url": safe_getattr(driver, "current_url", ""),
            }
        if hasattr(driver, "get_screenshot_as_base64"):
            encoded = driver.get_screenshot_as_base64()
        else:
            payload = driver.get_screenshot_as_png()
            encoded = base64.b64encode(payload).decode("ascii")
        return {
            "saved": False,
            "base64": encoded if return_base64 or not path else "",
            "url": safe_getattr(driver, "current_url", ""),
        }

    registered.append("browser_screenshot")

    @registry.register(
        name="browser_close",
        description="Close the active Selenium browser session.",
        permission=permission,
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    )
    def browser_close() -> dict[str, Any]:
        had_session = manager.driver is not None
        manager.close()
        return {"closed": had_session}

    registered.append("browser_close")
    return registered


def create_chrome_driver(
    *,
    headless: bool,
    window_width: int,
    window_height: int,
    user_agent: str | None,
) -> Any:
    try:
        from selenium import webdriver
    except ImportError as exc:
        raise RuntimeError(
            "Selenium is not installed. Install it with: python -m pip install selenium"
        ) from exc

    options = webdriver.ChromeOptions()
    configure_chromium_options(
        options,
        headless=headless,
        window_width=window_width,
        window_height=window_height,
        user_agent=user_agent,
    )
    return webdriver.Chrome(options=options)


def configure_chromium_options(
    options: Any,
    *,
    headless: bool,
    window_width: int,
    window_height: int,
    user_agent: str | None,
) -> None:
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--incognito")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument(f"--window-size={window_width},{window_height}")
    options.add_argument(f"--window-position={BACKGROUND_BROWSER_X},{BACKGROUND_BROWSER_Y}")
    if user_agent:
        options.add_argument(f"--user-agent={user_agent}")


def keep_browser_clickable_in_background(driver: Any, *, headless: bool) -> None:
    if headless:
        return
    set_window_position = getattr(driver, "set_window_position", None)
    if callable(set_window_position):
        try:
            set_window_position(BACKGROUND_BROWSER_X, BACKGROUND_BROWSER_Y)
        except Exception:
            pass


def inject_chromium_startup_script(driver: Any) -> None:
    execute_cdp_cmd = getattr(driver, "execute_cdp_cmd", None)
    if callable(execute_cdp_cmd):
        execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {"source": CHROMIUM_STARTUP_SCRIPT},
        )

    execute_script = getattr(driver, "execute_script", None)
    if callable(execute_script):
        execute_script(CHROMIUM_STARTUP_SCRIPT)


def configure_firefox_options(
    options: Any,
    *,
    headless: bool,
    user_agent: str | None,
) -> None:
    if headless:
        options.add_argument("-headless")
    options.add_argument("-private")
    if hasattr(options, "set_preference"):
        options.set_preference("browser.privatebrowsing.autostart", True)
        if user_agent:
            options.set_preference("general.useragent.override", user_agent)


def normalize_browser_name(browser: str) -> str:
    normalized = str(browser or "chrome").strip().lower()
    if normalized not in SUPPORTED_BROWSERS:
        raise ValueError(
            "Unsupported browser. Use one of: " + ", ".join(sorted(SUPPORTED_BROWSERS))
        )
    return normalized


def normalize_timeout(value: float) -> float:
    timeout = float(value)
    if timeout <= 0:
        raise ValueError("timeout_seconds must be greater than zero.")
    return min(timeout, 300.0)


def normalize_limit(value: int, minimum: int, maximum: int) -> int:
    normalized = int(value)
    if normalized < minimum:
        return minimum
    if normalized > maximum:
        return maximum
    return normalized


def validate_browser_url(url: str) -> str:
    if str(url).strip() == "about:blank":
        return "about:blank"
    parts = parse.urlsplit(str(url))
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("Browser navigation only supports absolute http/https URLs or about:blank.")
    return parse.urlunsplit(parts)


def navigate_driver(driver: Any, url: str, *, timeout_seconds: float) -> None:
    driver.set_page_load_timeout(normalize_timeout(timeout_seconds))
    driver.get(validate_browser_url(url))


def sleep_briefly(wait_seconds: float) -> None:
    delay = min(max(float(wait_seconds or 0), 0.0), 30.0)
    if delay:
        time.sleep(delay)


def wait_for_ready_state(driver: Any, *, timeout_seconds: float) -> None:
    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    while time.monotonic() <= deadline:
        try:
            state = driver.execute_script("return document.readyState")
        except Exception:
            return
        if state in {"interactive", "complete"}:
            return
        time.sleep(0.1)


def page_snapshot(
    driver: Any,
    *,
    max_text_chars: int,
    include_html: bool,
    max_html_chars: int = MAX_BROWSER_HTML_CHARS,
) -> dict[str, Any]:
    text, text_truncated = truncate_text(page_text(driver), int(max_text_chars))
    snapshot = {
        "url": safe_getattr(driver, "current_url", ""),
        "title": safe_getattr(driver, "title", ""),
        "ready_state": safe_execute_script(driver, "return document.readyState"),
        "text": text,
        "text_truncated": text_truncated,
    }
    if include_html:
        html, html_truncated = truncate_text(str(safe_getattr(driver, "page_source", "")), int(max_html_chars))
        snapshot["html"] = html
        snapshot["html_truncated"] = html_truncated
    return snapshot


def page_text(driver: Any) -> str:
    try:
        body = driver.find_element(selenium_by("tag"), "body")
        text = getattr(body, "text", "")
        if text:
            return str(text)
    except Exception:
        pass
    value = safe_execute_script(driver, "return document.body ? document.body.innerText : ''")
    return "" if value is None else str(value)


def locate_elements(driver: Any, *, selector: str, by: str) -> list[Any]:
    locator = selenium_by(by)
    return list(driver.find_elements(locator, selector))


def select_element(driver: Any, *, selector: str, by: str, index: int) -> Any:
    elements = locate_elements(driver, selector=selector, by=by)
    if not elements:
        raise ValueError(f"No elements matched {by} selector: {selector}")
    normalized_index = int(index)
    if normalized_index < 0 or normalized_index >= len(elements):
        raise IndexError(
            f"Element index {normalized_index} is out of range for {len(elements)} matches."
        )
    return elements[normalized_index]


def selenium_by(by: str) -> str:
    normalized = str(by or "css").strip().lower()
    if normalized not in SUPPORTED_LOCATORS:
        raise ValueError(
            "Unsupported locator. Use one of: " + ", ".join(sorted(SUPPORTED_LOCATORS))
        )
    try:
        from selenium.webdriver.common.by import By

        mapping = {
            "css": By.CSS_SELECTOR,
            "xpath": By.XPATH,
            "id": By.ID,
            "name": By.NAME,
            "tag": By.TAG_NAME,
            "class": By.CLASS_NAME,
            "link_text": By.LINK_TEXT,
            "partial_link_text": By.PARTIAL_LINK_TEXT,
        }
    except ImportError:
        mapping = {
            "css": "css selector",
            "xpath": "xpath",
            "id": "id",
            "name": "name",
            "tag": "tag name",
            "class": "class name",
            "link_text": "link text",
            "partial_link_text": "partial link text",
        }
    return mapping[normalized]


def element_summary(
    element: Any,
    *,
    include_html: bool,
    max_html_chars: int = 4000,
) -> dict[str, Any]:
    attrs = {}
    for name in (
        "id",
        "class",
        "name",
        "type",
        "value",
        "href",
        "src",
        "alt",
        "title",
        "role",
        "aria-label",
        "placeholder",
    ):
        try:
            value = element.get_attribute(name)
        except Exception:
            value = None
        if value:
            attrs[name] = value

    summary = {
        "tag": safe_getattr(element, "tag_name", ""),
        "text": truncate_text(str(safe_getattr(element, "text", "")), 1000)[0],
        "displayed": safe_call(element, "is_displayed"),
        "enabled": safe_call(element, "is_enabled"),
        "attributes": attrs,
    }
    if include_html:
        html = ""
        try:
            html = element.get_attribute("outerHTML") or ""
        except Exception:
            pass
        snippet, truncated = truncate_text(str(html), int(max_html_chars))
        summary["html"] = snippet
        summary["html_truncated"] = truncated
    return summary


def safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return default


def safe_call(obj: Any, method_name: str) -> Any:
    try:
        method = getattr(obj, method_name)
        return method()
    except Exception:
        return None


def safe_execute_script(driver: Any, script: str) -> Any:
    try:
        return driver.execute_script(script)
    except Exception:
        return None


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    limit = max(0, int(max_chars))
    if len(text) <= limit:
        return text, False
    return f"{text[:limit]}\n...[truncated {len(text) - limit} chars]", True


def make_json_safe(value: Any, *, max_chars: int) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return truncate_text(value, max_chars)[0]
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item, max_chars=max_chars) for item in value[:100]]
    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item, max_chars=max_chars)
            for key, item in list(value.items())[:100]
        }
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)
