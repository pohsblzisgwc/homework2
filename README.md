# Mini OpenClaw Upgraded

`testabc` 是一个本地工具驱动的 mini OpenClaw 风格 Agent 项目。它把 **OpenAI-compatible 模型调用、工具调用、历史管理、权限控制、GUI、QQ 托管、插件扩展** 组合在一起，目标不是只做一个聊天脚本，而是提供一个可以在本地工作区里执行真实任务的轻量 Agent 运行时。

如果只用一句话概括：  
**这是一个可通过 CLI、Qt GUI 或 NapCatQQ 接入的本地智能助手框架，能够读写文件、访问网页、运行测试、操作 Git、识别图片，并按需委派子 Agent。**

## 项目当前具备什么

| 能力 | 说明 |
| --- | --- |
| 多入口运行 | 支持交互式 CLI、单次 `--prompt`、Qt GUI、NapCat reverse HTTP bridge |
| 模型接入 | 使用 OpenAI-compatible `/chat/completions` 接口，支持流式输出、重试、token 统计、`reasoning_content` 兼容处理 |
| 本地工具 | 文件、HTTP、浏览器、图像识别、搜索、补丁、Git、测试、终端、SQLite 记忆、QQ 消息/图片/文件 |
| 历史管理 | 支持持久化对话历史、GUI 多会话上下文、长对话自动压缩 |
| 扩展能力 | 支持 Skill 文本、工具插件、可选子 Agent 与并行委派 |
| 安全控制 | 支持文件根目录约束、权限开关、终端命令白名单/黑名单、是否启用网络/浏览器/QQ/终端等能力 |

## 代码结构怎么理解

项目可以按 4 层来理解：

1. **Agent 核心**
   - [testabc/agent.py](testabc/agent.py)：主循环、工具调用、自动压缩上下文、并行工具执行、文件修改任务保护
   - [testabc/llm.py](testabc/llm.py)：OpenAI-compatible 客户端、流式响应、重试、错误诊断、token 统计
   - [testabc/history.py](testabc/history.py)：历史读写

2. **运行时装配**
   - [testabc/config.py](testabc/config.py)：命令行 / 环境变量 / JSON 配置合并
   - [testabc/runtime.py](testabc/runtime.py)：把配置、LLM、工具注册表、Skill、子 Agent 串起来
   - [testabc/tools.py](testabc/tools.py)：默认工具总入口、路径沙箱、权限控制

3. **交互入口**
   - [testabc/__main__.py](testabc/__main__.py)：CLI 入口
   - [testabc/gui.py](testabc/gui.py)、[testabc/gui_qt.py](testabc/gui_qt.py)：Qt GUI
   - [testabc/napcat_bridge.py](testabc/napcat_bridge.py)：NapCatQQ 托管桥接

4. **能力模块**
   - 文件、HTTP、浏览器、图像、搜索、补丁、Git、测试、终端、记忆、QQ、插件、子 Agent 都拆在独立模块里，便于单独维护与扩展。

## 运行链路

一次典型请求会经历：

1. 读取配置并构造 Agent
2. 加载历史、Skill、插件和默认工具
3. 把用户输入送入模型
4. 模型决定直接回答还是调用工具
5. Agent 执行工具并把结果回填给模型
6. 达到可回答状态后返回最终结果
7. 持久化历史；必要时在下一轮开始前压缩旧上下文

当多个工具都被标记为 `parallel_safe` 时，Agent 会自动并行执行这些调用；启用子 Agent 后，也可以把独立子任务并行分派出去。

## 环境要求

- Python `>=3.9`
- GUI：`PySide6`
- 浏览器自动化：`selenium`

`pyproject.toml` 当前运行依赖：

- `selenium>=4.17`
- `PySide6>=6.7`

开发依赖见 `dev-requirements.txt`。

## 安装

以下示例使用 PowerShell：

```powershell
cd c:\projects\new
python -m pip install -e .
python -m pip install -r dev-requirements.txt
```

安装后可直接使用：

- `python -m testabc`
- `testabc`
- `testabc-gui`

## 快速开始

### 1. 交互式 CLI

```powershell
cd c:\projects\new
$env:AIPAIBOX_API_KEY="你的模型 API Key"
python -m testabc
```

### 2. 单次任务

```powershell
python -m testabc --prompt "总结当前工作区，并列出可用工具"
```

### 3. Qt GUI

```powershell
python -m testabc --gui
```

### 4. NapCatQQ 托管

```powershell
python -m testabc --napcat-serve
```

更完整的 QQ 配置见 [NAPCAT_QQ_BRIDGE.md](NAPCAT_QQ_BRIDGE.md)。

## 配置方式

配置优先级从高到低为：

1. 命令行参数
2. 环境变量
3. `.mini_openclaw_config.json`
4. 代码默认值

仓库内置示例配置：[.mini_openclaw_config.example.json](.mini_openclaw_config.example.json)

### 常见配置文件

| 文件 | 作用 |
| --- | --- |
| `.mini_openclaw_config.json` | 主运行配置 |
| `.mini_openclaw_history.json` | 默认对话历史 |
| `.mini_openclaw_history_contexts/` | GUI 多会话历史目录 |
| `.mini_openclaw_memory.sqlite3` | 持久化记忆库 |
| `.qq_bot_config.json` | NapCat HTTP API 配置 |
| `.napcat_bridge_config.json` | NapCat bridge 行为配置 |

### 常用环境变量

| 变量 | 说明 |
| --- | --- |
| `AIPAIBOX_API_KEY` / `OPENAI_API_KEY` | 模型 API Key |
| `AIPAIBOX_BASE_URL` / `OPENAI_BASE_URL` | 模型服务地址 |
| `AIPAIBOX_MODEL` / `OPENAI_MODEL` | 模型名 |
| `MINI_OPENCLAW_AUTO_COMPRESS_CONTEXT` | 是否自动压缩旧上下文 |
| `MINI_OPENCLAW_BROWSER_HEADLESS` | 浏览器默认是否无头运行 |
| `MINI_OPENCLAW_SKILL_FILES` | 额外 Skill 文件列表 |
| `MINI_OPENCLAW_TOOL_PLUGINS` | 额外工具插件列表 |
| `MINI_OPENCLAW_ENABLE_SUB_AGENT` | 是否启用子 Agent |
| `MINI_OPENCLAW_ALLOW_FILE_READ` / `MINI_OPENCLAW_ALLOW_FILE_WRITE` | 文件权限 |
| `MINI_OPENCLAW_ALLOW_HTTP_REQUEST` | HTTP 工具权限 |
| `MINI_OPENCLAW_ALLOW_BROWSER_AUTOMATION` | 浏览器工具权限 |
| `MINI_OPENCLAW_ALLOW_QQ_SEND` | QQ 工具权限 |
| `MINI_OPENCLAW_ALLOW_TERMINAL` | 终端工具权限 |

更多字段可以直接参考示例配置文件或运行：

```powershell
python -m testabc --help
```

## 历史、记忆与 GUI Context

### 对话历史

- 默认保存在 `.mini_openclaw_history.json`
- 使用 `--no-history` 可关闭持久化
- GUI 会在默认历史文件旁创建 `.mini_openclaw_history_contexts/`，用于管理多个会话上下文

### 自动压缩上下文

长对话默认启用自动压缩：

- `auto_compress_context = true`
- `compress_context_after_turns = 24`
- `compress_context_keep_last_turns = 8`

设计方式不是粗暴裁剪，而是：

1. 保留最近若干轮原始消息
2. 把更早轮次压缩成隐藏 `system` 摘要
3. 如果模型摘要失败，则退回到本地确定性摘要逻辑

这样可以在控制上下文体积的同时，尽量保留继续工作的必要信息。

### 持久化记忆

记忆工具基于 SQLite：

- `save_memory`
- `get_memory`
- `search_memory`
- `list_memories`
- `delete_memory`

默认数据库位于工作区下的 `.mini_openclaw_memory.sqlite3`。

## GUI 能力

Qt GUI 当前不只是“把 CLI 套一层界面”，还支持：

- 多会话 Context 管理
- 流式输出
- Markdown 渲染
- 工具调用卡片与结果展开
- 子 Agent / 并行任务进度展示
- 对历史回复执行复制、删除、重试
- 深色 / 浅色主题切换
- 图形化设置面板
- 直接启动或停止 QQ Hosting

GUI 入口：

```powershell
python -m testabc --gui
```

## 工具能力总览

默认工具由 [testabc/tools.py](testabc/tools.py) 统一注册。

| 分组 | 工具 |
| --- | --- |
| 基础文件 | `get_special_directory`、`list_files`、`read_text_file`、`write_text_file`、`search_text` |
| HTTP / 文本处理 | `http_request`、`parse_html`、`extract_json`、`extract_regex`、`transform_text` |
| 浏览器自动化 | `browser_open`、`browser_navigate`、`browser_snapshot`、`browser_find_elements`、`browser_click`、`browser_type`、`browser_wait_for`、`browser_execute_script`、`browser_screenshot`、`browser_close` |
| 文件操作 | `copy_file`、`copy_directory`、`move_path`、`rename_path`、`delete_file`、`delete_directory`、`get_file_info`、`create_directory`、`read_binary_file`、`write_binary_file`、`zip_path`、`unzip_archive`、`cleanup_temporary_files` |
| 图像能力 | `recognize_image` |
| 搜索与定位 | `search_regex`、`find_files`、`find_definition` |
| 补丁与文本修改 | `replace_in_file`、`insert_at_line`、`apply_unified_diff`、`delete_lines` |
| Git | `git_status`、`git_diff`、`git_log`、`git_add`、`git_commit`、`git_branch`、`git_checkout`、`git_show` |
| 测试 | `run_pytest`、`run_unittest`、`run_test_command` |
| 终端 | `run_python_code`、`run_terminal_command` |
| 记忆 | `save_memory`、`get_memory`、`search_memory`、`list_memories`、`delete_memory` |
| QQ | `send_qq_private_message`、`send_qq_group_message`、`send_qq_private_image`、`send_qq_group_image`、`send_qq_private_file`、`send_qq_group_file`、`get_qq_image`、`get_qq_file`、`ocr_qq_image`、`get_qq_group_file_url`、`get_qq_private_file_url` |
| 子 Agent | `delegate_file_analysis`、`delegate_agent_task`、`delegate_parallel_tasks` |

其中：

- `recognize_image` 使用当前配置的视觉模型分析本地图片、URL、`data:image` 或 `base64://` 图片
- `run_python_code` 用当前解释器直接执行 Python 片段
- 终端、浏览器、HTTP、文件写入、QQ 发送等能力都受权限配置约束

## 浏览器自动化

浏览器工具实现位于 [testabc/browser_tools.py](testabc/browser_tools.py)：

- 支持 `chrome`、`edge`、`firefox`
- 使用 Selenium WebDriver
- Chromium 浏览器会注入 [testabc/stealth.min.js](testabc/stealth.min.js)
- 默认在后台运行
- `--browser-headed` 可切换为有头模式

常用参数：

```powershell
python -m testabc --browser-headless
python -m testabc --browser-headed
python -m testabc --allow-browser-automation
python -m testabc --no-browser-automation
```

浏览器联调示例可参考 [tests/testselenium.py](tests/testselenium.py)。

## NapCatQQ 托管

NapCat bridge 能把 QQ 私聊 / 群聊事件转成 Agent 请求，并将结果再发回 QQ：

- 私聊默认可直接处理
- 群聊默认要求 `@bot`
- 支持回复拆分、白名单、owner handoff
- 能提取图片、文件、语音、视频等附件元数据
- 当配置允许时，可把收到的图片作为视觉输入交给模型分析

Agent 侧还提供完整 QQ 工具，包括发文字、发图片、传文件、获取文件 URL、OCR 等。

详细部署说明见 [NAPCAT_QQ_BRIDGE.md](NAPCAT_QQ_BRIDGE.md)。

## Skill、插件与子 Agent

### Skill

Skill 文件只会把额外指令追加到系统提示词，不注册代码工具。

示例：

- [skills/example_project_skill.md](skills/example_project_skill.md)

### 工具插件

插件会在启动时动态导入，并向 `ToolRegistry` 注册工具。支持的入口函数名：

- `register_tools(registry)`
- `register_tool_plugin(registry)`
- `setup_plugin(registry)`

示例插件：

- [plugins/demo_project_tools.py](plugins/demo_project_tools.py)

该示例会注册 `project_summary` 工具。

快速试用：

```powershell
python -m testabc `
  --skill-file .\skills\example_project_skill.md `
  --tool-plugin .\plugins\demo_project_tools.py `
  --prompt "调用 project_summary 工具总结当前工作区"
```

### 子 Agent

启用后可使用：

- `delegate_file_analysis`
- `delegate_agent_task`
- `delegate_parallel_tasks`

特点：

- 子 Agent 继承当前工具与权限
- 支持有界任务分派
- 支持并行运行多个 worker
- 当前实现限制委派深度，避免无限递归

启用方式：

```powershell
python -m testabc --enable-sub-agent
```

## 权限与安全

默认可通过配置控制本地能力暴露范围。

### 常见开关

```powershell
python -m testabc --no-http-request
python -m testabc --no-browser-automation
python -m testabc --no-file-read
python -m testabc --no-file-write
python -m testabc --no-qq-send
python -m testabc --no-terminal
python -m testabc --sandboxed
python -m testabc --full-access
```

### 文件访问边界

文件工具默认以工作区为根；还可以额外开放特殊目录或绝对路径：

```powershell
python -m testabc --file-access-root desktop
python -m testabc --file-access-root downloads
python -m testabc --file-access-root C:\work\shared
```

支持的特殊目录别名包括：

- `workspace`
- `home`
- `desktop`
- `documents`
- `downloads`
- `temp`

### 终端限制

```powershell
python -m testabc --terminal-allowed-command python
python -m testabc --terminal-allowed-command pytest
python -m testabc --terminal-blocked-command git
python -m testabc --terminal-no-multiline
```

默认阻止列表见 [.mini_openclaw_config.example.json](.mini_openclaw_config.example.json)，包含 `rm`、`del`、`erase`、`rmdir`、`shutdown`、`diskpart` 等命令。

## 测试

全量 `unittest`：

```powershell
cd c:\projects\new
python -m unittest discover -s tests
```

运行指定测试类：

```powershell
python -m unittest tests.test_testabc.MiniOpenClawTests
```

如果要运行 `pytest` 或使用内置的 `run_pytest` 工具，请先安装 `dev-requirements.txt`。

## 项目结构

```text
c:\projects\new
├── testabc
│   ├── __main__.py
│   ├── agent.py
│   ├── browser_tools.py
│   ├── config.py
│   ├── file_tools.py
│   ├── git_tools.py
│   ├── gui.py
│   ├── gui_contexts.py
│   ├── gui_helpers.py
│   ├── gui_qt.py
│   ├── history.py
│   ├── http_tools.py
│   ├── image_tools.py
│   ├── llm.py
│   ├── memory_tools.py
│   ├── napcat_bridge.py
│   ├── patch_tools.py
│   ├── plugin_loader.py
│   ├── qqbot.py
│   ├── runtime.py
│   ├── search_tools.py
│   ├── stealth.min.js
│   ├── subagent_tools.py
│   ├── terminal_tools.py
│   ├── test_tools.py
│   └── tools.py
├── tests
│   ├── test_testabc.py
│   └── testselenium.py
├── plugins
│   └── demo_project_tools.py
├── skills
│   └── example_project_skill.md
├── SnakeGame/                  # 独立示例内容，不属于主 Agent 实现
├── .mini_openclaw_config.example.json
├── NAPCAT_QQ_BRIDGE.md
├── UPGRADE_ROADMAP.md
└── pyproject.toml
```

## 相关文档

- [NAPCAT_QQ_BRIDGE.md](NAPCAT_QQ_BRIDGE.md)
- [UPGRADE_ROADMAP.md](UPGRADE_ROADMAP.md)
