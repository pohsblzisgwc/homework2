from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib import error, request


DEFAULT_NAPCAT_API_BASE_URL = "http://127.0.0.1:3000"

MessageSegment = dict[str, Any]
MessageContent = str | list[MessageSegment]


class QQBotError(RuntimeError):
    """Raised when NapCat configuration or OneBot HTTP requests fail."""


@dataclass
class QQBotConfig:
    api_base_url: str = DEFAULT_NAPCAT_API_BASE_URL
    access_token: Optional[str] = None
    timeout: int = 30

    @property
    def resolved_api_base_url(self) -> str:
        base_url = self.api_base_url.strip() or DEFAULT_NAPCAT_API_BASE_URL
        return base_url.rstrip("/")


def load_qq_bot_config(config_path: Path) -> QQBotConfig:
    if not config_path.exists():
        raise QQBotError(
            f"NapCat config file does not exist: {config_path}. "
            "Create .qq_bot_config.json with api_base_url/access_token."
        )

    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise QQBotError(f"NapCat config is not valid JSON: {config_path}") from exc

    if not isinstance(payload, dict):
        raise QQBotError("NapCat config must contain a JSON object.")

    if payload.get("appid") or payload.get("secret"):
        raise QQBotError(
            "The QQ bot config format has changed for NapCat. "
            "Use api_base_url/access_token instead of appid/secret."
        )

    api_base_url = str(
        payload.get("api_base_url")
        or payload.get("base_url")
        or build_api_base_url(payload)
    ).strip()
    access_token = str(payload.get("access_token") or payload.get("token") or "").strip() or None
    timeout_value = payload.get("timeout", 30)

    try:
        timeout = int(timeout_value)
    except (TypeError, ValueError) as exc:
        raise QQBotError("NapCat config field 'timeout' must be an integer.") from exc

    if timeout <= 0:
        raise QQBotError("NapCat config field 'timeout' must be greater than zero.")

    return QQBotConfig(
        api_base_url=api_base_url or DEFAULT_NAPCAT_API_BASE_URL,
        access_token=access_token,
        timeout=timeout,
    )


def build_api_base_url(payload: dict[str, Any]) -> str:
    host = str(payload.get("host", "127.0.0.1")).strip() or "127.0.0.1"
    port = payload.get("port", 3000)
    try:
        port_value = int(port)
    except (TypeError, ValueError) as exc:
        raise QQBotError("NapCat config field 'port' must be an integer.") from exc
    return f"http://{host}:{port_value}"


def call_onebot_api(
    config: QQBotConfig,
    *,
    action: str,
    params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    normalized_action = action.strip().lstrip("/")
    if not normalized_action:
        raise QQBotError("OneBot action must not be empty.")

    request_body = json.dumps(params or {}, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if config.access_token:
        headers["Authorization"] = f"Bearer {config.access_token}"

    onebot_request = request.Request(
        url=f"{config.resolved_api_base_url}/{normalized_action}",
        data=request_body,
        headers=headers,
        method="POST",
    )

    try:
        with request.urlopen(onebot_request, timeout=config.timeout) as response:
            payload = json.load(response)
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise QQBotError(
            f"NapCat HTTP API '{normalized_action}' failed with HTTP {exc.code}: {detail}"
        ) from exc
    except error.URLError as exc:
        raise QQBotError(f"Could not reach NapCat HTTP API: {exc.reason}") from exc

    if not isinstance(payload, dict):
        raise QQBotError(f"NapCat HTTP API '{normalized_action}' returned a non-object response.")

    status = str(payload.get("status", "")).strip().lower()
    retcode = payload.get("retcode", 0)
    if status and status not in {"ok", "async"}:
        raise QQBotError(
            f"NapCat HTTP API '{normalized_action}' returned status={status}: "
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
    if str(retcode).strip() not in {"", "0"}:
        raise QQBotError(
            f"NapCat HTTP API '{normalized_action}' returned retcode={retcode}: "
            f"{json.dumps(payload, ensure_ascii=False)}"
        )

    return payload


def send_private_message(
    config: QQBotConfig,
    *,
    user_id: str | int,
    content: MessageContent,
    auto_escape: bool = False,
) -> dict[str, Any]:
    normalized_user_id = normalize_chat_id(user_id, field_name="user_id")
    message = normalize_message_content(content)
    return call_onebot_api(
        config,
        action="send_private_msg",
        params={
            "user_id": normalized_user_id,
            "message": message,
            "auto_escape": bool(auto_escape),
        },
    )


def send_group_message(
    config: QQBotConfig,
    *,
    group_id: str | int,
    content: MessageContent,
    auto_escape: bool = False,
) -> dict[str, Any]:
    normalized_group_id = normalize_chat_id(group_id, field_name="group_id")
    message = normalize_message_content(content)
    return call_onebot_api(
        config,
        action="send_group_msg",
        params={
            "group_id": normalized_group_id,
            "message": message,
            "auto_escape": bool(auto_escape),
        },
    )


def send_private_image(
    config: QQBotConfig,
    *,
    user_id: str | int,
    image: str,
    caption: str = "",
    summary: Optional[str] = None,
    auto_escape: bool = False,
) -> dict[str, Any]:
    return send_private_message(
        config,
        user_id=user_id,
        content=build_image_message_content(image, caption=caption, summary=summary),
        auto_escape=auto_escape,
    )


def send_group_image(
    config: QQBotConfig,
    *,
    group_id: str | int,
    image: str,
    caption: str = "",
    summary: Optional[str] = None,
    auto_escape: bool = False,
) -> dict[str, Any]:
    return send_group_message(
        config,
        group_id=group_id,
        content=build_image_message_content(image, caption=caption, summary=summary),
        auto_escape=auto_escape,
    )


def upload_private_file(
    config: QQBotConfig,
    *,
    user_id: str | int,
    file: str,
    name: str,
) -> dict[str, Any]:
    normalized_user_id = normalize_chat_id(user_id, field_name="user_id")
    normalized_file = normalize_media_reference(file, field_name="file")
    normalized_name = normalize_media_reference(name, field_name="name")
    return call_onebot_api(
        config,
        action="upload_private_file",
        params={
            "user_id": normalized_user_id,
            "file": normalized_file,
            "name": normalized_name,
        },
    )


def upload_group_file(
    config: QQBotConfig,
    *,
    group_id: str | int,
    file: str,
    name: str,
    folder: str = "",
) -> dict[str, Any]:
    normalized_group_id = normalize_chat_id(group_id, field_name="group_id")
    params: dict[str, Any] = {
        "group_id": normalized_group_id,
        "file": normalize_media_reference(file, field_name="file"),
        "name": normalize_media_reference(name, field_name="name"),
    }
    normalized_folder = str(folder or "").strip()
    if normalized_folder:
        params["folder"] = normalized_folder
    return call_onebot_api(
        config,
        action="upload_group_file",
        params=params,
    )


def get_image(
    config: QQBotConfig,
    *,
    file: str,
) -> dict[str, Any]:
    return call_onebot_api(
        config,
        action="get_image",
        params={"file": normalize_media_reference(file, field_name="file")},
    )


def get_file(
    config: QQBotConfig,
    *,
    file: Optional[str] = None,
    file_id: Optional[str] = None,
    file_type: Optional[str] = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if file:
        params["file"] = normalize_media_reference(file, field_name="file")
    if file_id:
        params["file_id"] = normalize_media_reference(file_id, field_name="file_id")
    if file_type:
        params["type"] = str(file_type).strip()
    if not params.get("file") and not params.get("file_id"):
        raise QQBotError("Either file or file_id is required.")
    return call_onebot_api(config, action="get_file", params=params)


def get_group_file_url(
    config: QQBotConfig,
    *,
    group_id: str | int,
    file_id: str,
    busid: str | int,
) -> dict[str, Any]:
    return call_onebot_api(
        config,
        action="get_group_file_url",
        params={
            "group_id": normalize_chat_id(group_id, field_name="group_id"),
            "file_id": normalize_media_reference(file_id, field_name="file_id"),
            "busid": busid,
        },
    )


def get_private_file_url(
    config: QQBotConfig,
    *,
    file_id: str,
) -> dict[str, Any]:
    return call_onebot_api(
        config,
        action="get_private_file_url",
        params={"file_id": normalize_media_reference(file_id, field_name="file_id")},
    )


def ocr_image(
    config: QQBotConfig,
    *,
    image: str,
    enhanced: bool = True,
) -> dict[str, Any]:
    action = ".ocr_image" if enhanced else "ocr_image"
    return call_onebot_api(
        config,
        action=action,
        params={"image": normalize_media_reference(image, field_name="image")},
    )


def build_text_segment(text: str) -> MessageSegment:
    return {
        "type": "text",
        "data": {
            "text": str(text),
        },
    }


def build_at_segment(user_id: str | int) -> MessageSegment:
    normalized_user_id = normalize_chat_id(user_id, field_name="user_id")
    return {
        "type": "at",
        "data": {
            "qq": str(normalized_user_id),
        },
    }


def build_image_segment(
    file: str,
    *,
    url: Optional[str] = None,
    summary: Optional[str] = None,
    sub_type: Optional[str | int] = None,
) -> MessageSegment:
    data: dict[str, Any] = {
        "file": normalize_media_reference(file, field_name="file"),
    }
    if url:
        data["url"] = str(url).strip()
    if summary:
        data["summary"] = str(summary).strip()
    if sub_type is not None and str(sub_type).strip():
        data["sub_type"] = sub_type
    return {"type": "image", "data": data}


def build_file_segment(
    file: str,
    *,
    name: Optional[str] = None,
) -> MessageSegment:
    data: dict[str, Any] = {
        "file": normalize_media_reference(file, field_name="file"),
    }
    if name:
        data["name"] = str(name).strip()
    return {"type": "file", "data": data}


def build_image_message_content(
    image: str,
    *,
    caption: str = "",
    summary: Optional[str] = None,
) -> list[MessageSegment]:
    segments: list[MessageSegment] = []
    normalized_caption = str(caption or "").strip()
    if normalized_caption:
        segments.append(build_text_segment(normalized_caption + "\n"))
    segments.append(build_image_segment(image, summary=summary))
    return segments


def normalize_chat_id(value: str | int, *, field_name: str) -> str:
    text = str(value).strip()
    if not text:
        raise QQBotError(f"{field_name} is required.")
    return text


def normalize_media_reference(value: str, *, field_name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise QQBotError(f"{field_name} is required.")
    return text


def normalize_message_content(content: MessageContent) -> MessageContent:
    if isinstance(content, str):
        if not content.strip():
            raise QQBotError("content must not be empty.")
        return content
    if isinstance(content, list):
        if not content:
            raise QQBotError("content must not be an empty segment list.")
        return content
    raise QQBotError("content must be either a string or a list of message segments.")
