# MiniClaw NapCat Bridge

This project uses NapCatQQ through OneBot 11 with:

- HTTP API for sending messages
- reverse HTTP event delivery for receiving QQ messages
- Mini OpenClaw as the reply engine

Official NapCat references:

- Network transport: <https://www.napcat.wiki/onebot/network>
- Framework integration: <https://www.napcat.wiki/use/integration>
- API docs: <https://www.napcat.wiki/develop/api/doc>
- Basic event structure: <https://www.napcat.wiki/onebot/basic_event>

## Files

- workspace root `.qq_bot_config.json`: NapCat HTTP API settings
- workspace root `.napcat_bridge_config.json`: bridge behavior settings
- [testabc/napcat_bridge.py](/c:/projects/python/test1/testabc_project/testabc/napcat_bridge.py): incoming event server and auto-reply flow
- [testabc/qqbot.py](/c:/projects/python/test1/testabc_project/testabc/qqbot.py): NapCat OneBot HTTP client

## NapCat API config

Example `.qq_bot_config.json`:

```json
{
  "api_base_url": "http://127.0.0.1:8090",
  "access_token": "",
  "timeout": 30
}
```

## Bridge config

Example `.napcat_bridge_config.json`:

```json
{
  "listen_host": "127.0.0.1",
  "listen_port": 18090,
  "callback_path": "/napcat/event",
  "qq_config_path": ".qq_bot_config.json",
  "history_dir": ".mini_openclaw_qq_history",
  "inbound_bearer_token": "",
  "private_prefixes": [],
  "group_prefixes": [],
  "require_at_in_group": true,
  "mention_sender_in_group": true,
  "split_reply_chars": 1200,
  "owner_handoff_message": "当前 QQ 正由 AI 暂时托管。这个问题我现在无法准确处理，或者需要征得号主同意，请等待号主上线后再回复。",
  "allowed_private_users": [],
  "allowed_group_ids": []
}
```

Behavior:

- private messages are handled automatically by default
- group messages require `@bot` by default
- long replies are split automatically
- if the request is unknown, hard to answer safely, or requires the owner's consent, the bridge sends `owner_handoff_message`

## Start the bridge

Run from the project directory:

```powershell
python -m testabc --config ..\.mini_openclaw_config.json --napcat-serve
```

Expected startup output:

```text
NapCat bridge listening on http://127.0.0.1:18090/napcat/event
NapCat API base URL: http://127.0.0.1:8090
```

Then configure NapCat reverse HTTP to post events to:

```text
http://127.0.0.1:18090/napcat/event
```

## Agent-side QQ tools

The tool registry exposes:

- `send_qq_private_message`
- `send_qq_group_message`
- `send_qq_private_image`
- `send_qq_group_image`
- `send_qq_private_file`
- `send_qq_group_file`
- `get_qq_image`
- `get_qq_file`
- `get_qq_group_file_url`
- `get_qq_private_file_url`
- `ocr_qq_image`

The normal local image recognition tool is also available when the agent is
created from runtime settings:

- `recognize_image`

## Images and Files

Incoming QQ image/file segments are rendered into the prompt as attachment
metadata. Image segments that include a public `url` are also attached to the
model request as vision input, so a vision-capable OpenAI-compatible model can
inspect them directly.

Bridge config options:

```json
{
  "enable_image_vision": true,
  "max_vision_images": 4
}
```

Notes:

- Use `send_qq_private_image` / `send_qq_group_image` for image messages.
- Use `send_qq_private_file` / `send_qq_group_file` for file uploads.
- Use `get_qq_image`, `get_qq_file`, and file URL tools to resolve received
  NapCat file ids/resources before downloading or analyzing them.
- Use `ocr_qq_image` for NapCat OCR, and `recognize_image` for general visual
  description/OCR through the configured model.
