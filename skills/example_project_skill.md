# Example Project Skill

Use this skill as a small project workflow reminder when working in this repository.

- Treat `SnakeGame/` as unrelated sample content unless the user explicitly asks about it.
- Prefer reading the relevant module and its tests before changing behavior.
- Use `python -m unittest discover -s tests` for broad validation, and focused `unittest` targets for narrow changes.
- When browser tools are available, capture page content with tools and summarize it yourself instead of asking the user to inspect the browser window.
- When adding a reusable local capability, prefer a tool plugin under `plugins/`; when adding reusable instructions, prefer a skill file under `skills/`.
- Keep README updates in Chinese unless the surrounding section is intentionally English.
