from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse


DEFAULT_IMAGE_RECOGNITION_PROMPT = (
    "Describe this image carefully. If it contains visible text, transcribe the text. "
    "Mention important objects, people, layout, and anything that looks relevant."
)
DEFAULT_MAX_LOCAL_IMAGE_BYTES = 20 * 1024 * 1024
IMAGE_DETAIL_VALUES = {"auto", "low", "high"}


def register_image_recognition_tool(
    registry: Any,
    *,
    llm_factory: Callable[[], Any] | None = None,
) -> list[str]:
    if llm_factory is None:
        return []

    @registry.register(
        name="recognize_image",
        description=(
            "Recognize, describe, or OCR an image using the configured vision-capable "
            "OpenAI-compatible model. Accepts a local image path, http(s) image URL, "
            "data:image URL, or base64:// payload."
        ),
        parameters={
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": "Local image path, absolute http(s) URL, data:image URL, or base64:// payload.",
                },
                "prompt": {
                    "type": "string",
                    "description": "What to recognize or extract from the image.",
                    "default": DEFAULT_IMAGE_RECOGNITION_PROMPT,
                },
                "detail": {
                    "type": "string",
                    "description": "Vision detail hint for compatible providers.",
                    "default": "auto",
                    "enum": sorted(IMAGE_DETAIL_VALUES),
                },
                "mime_type": {
                    "type": "string",
                    "description": "MIME type used when image is a local path or base64 payload.",
                    "default": "",
                },
                "max_local_bytes": {
                    "type": "integer",
                    "description": "Maximum local image bytes to inline as a data URL.",
                    "default": DEFAULT_MAX_LOCAL_IMAGE_BYTES,
                },
            },
            "required": ["image"],
            "additionalProperties": False,
        },
    )
    def recognize_image(
        image: str,
        prompt: str = DEFAULT_IMAGE_RECOGNITION_PROMPT,
        detail: str = "auto",
        mime_type: str = "",
        max_local_bytes: int = DEFAULT_MAX_LOCAL_IMAGE_BYTES,
    ) -> dict[str, Any]:
        content_part, source_kind, source_preview = build_image_content_part(
            registry,
            image=image,
            detail=detail,
            mime_type=mime_type,
            max_local_bytes=max_local_bytes,
        )
        text_prompt = str(prompt or DEFAULT_IMAGE_RECOGNITION_PROMPT).strip()
        if not text_prompt:
            text_prompt = DEFAULT_IMAGE_RECOGNITION_PROMPT

        client = llm_factory()
        turn = client.complete(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_prompt},
                        content_part,
                    ],
                }
            ],
            [],
        )
        return {
            "description": str(turn.content or "").strip(),
            "source_kind": source_kind,
            "source": source_preview,
            "finish_reason": turn.finish_reason,
            "usage": {
                "prompt_tokens": turn.usage.prompt_tokens,
                "completion_tokens": turn.usage.completion_tokens,
                "total_tokens": turn.usage.total_tokens,
            },
        }

    return ["recognize_image"]


def build_image_content_part(
    registry: Any,
    *,
    image: str,
    detail: str = "auto",
    mime_type: str = "",
    max_local_bytes: int = DEFAULT_MAX_LOCAL_IMAGE_BYTES,
) -> tuple[dict[str, Any], str, str]:
    normalized = str(image or "").strip()
    if not normalized:
        raise ValueError("image is required.")

    detail_value = normalize_detail(detail)
    image_url = ""
    source_kind = "url"
    source_preview = normalized

    if normalized.lower().startswith(("http://", "https://")):
        image_url = normalized
    elif normalized.lower().startswith("data:image/"):
        image_url = normalized
        source_kind = "data_url"
        source_preview = preview_data_url(normalized)
    elif normalized.lower().startswith("base64://"):
        payload = normalized[len("base64://") :].strip()
        if not payload:
            raise ValueError("base64:// image payload is empty.")
        mime = normalize_image_mime_type(mime_type, None)
        image_url = f"data:{mime};base64,{payload}"
        source_kind = "base64"
        source_preview = "base64://..."
    elif normalized.lower().startswith("file://"):
        target = local_path_from_file_url(registry, normalized)
        image_url = local_image_to_data_url(
            target,
            mime_type=mime_type,
            max_local_bytes=max_local_bytes,
        )
        source_kind = "local_file"
        source_preview = display_path(registry, target)
    else:
        target = resolve_local_image_path(registry, normalized)
        image_url = local_image_to_data_url(
            target,
            mime_type=mime_type,
            max_local_bytes=max_local_bytes,
        )
        source_kind = "local_file"
        source_preview = display_path(registry, target)

    payload: dict[str, Any] = {"url": image_url}
    if detail_value in {"low", "high"}:
        payload["detail"] = detail_value
    return {"type": "image_url", "image_url": payload}, source_kind, source_preview


def normalize_detail(value: str) -> str:
    normalized = str(value or "auto").strip().lower()
    if normalized not in IMAGE_DETAIL_VALUES:
        raise ValueError("detail must be one of: auto, low, high.")
    return normalized


def resolve_local_image_path(registry: Any, user_path: str) -> Path:
    if not registry.permissions.is_allowed("file.read"):
        raise PermissionError("Local image recognition requires file.read permission.")
    target = Path(registry.resolve_path(user_path))
    if not target.exists():
        raise FileNotFoundError(f"Image file does not exist: {user_path}")
    if not target.is_file():
        raise IsADirectoryError(f"Image path is not a file: {user_path}")
    return target


def local_path_from_file_url(registry: Any, url: str) -> Path:
    parsed = urlparse(url)
    if parsed.netloc and parsed.netloc not in {"localhost", "127.0.0.1"}:
        raise ValueError("Only local file:// image URLs are supported.")
    path_text = unquote(parsed.path or "")
    if path_text.startswith("/") and len(path_text) >= 4 and path_text[2] == ":":
        path_text = path_text[1:]
    if not path_text:
        raise ValueError("file:// image URL did not contain a local path.")
    return resolve_local_image_path(registry, path_text)


def local_image_to_data_url(
    path: Path,
    *,
    mime_type: str = "",
    max_local_bytes: int = DEFAULT_MAX_LOCAL_IMAGE_BYTES,
) -> str:
    limit = int(max_local_bytes)
    if limit <= 0:
        raise ValueError("max_local_bytes must be greater than zero.")
    size = path.stat().st_size
    if size > limit:
        raise ValueError(
            f"Local image is too large: {size} bytes exceeds {limit} bytes."
        )
    data = path.read_bytes()
    mime = normalize_image_mime_type(mime_type, path)
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def normalize_image_mime_type(mime_type: str, path: Path | None) -> str:
    normalized = str(mime_type or "").strip().lower()
    if not normalized and path is not None:
        guessed, _encoding = mimetypes.guess_type(str(path))
        normalized = str(guessed or "").strip().lower()
    if not normalized:
        normalized = "image/png"
    if not normalized.startswith("image/"):
        raise ValueError("mime_type must be an image/* MIME type.")
    return normalized


def preview_data_url(value: str) -> str:
    prefix = value.split(",", 1)[0]
    return f"{prefix},..."


def display_path(registry: Any, path: Path) -> str:
    if hasattr(registry, "display_path"):
        return registry.display_path(path)
    return str(path)
