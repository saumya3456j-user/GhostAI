# Ghost AI Workspace Rules

## Automatic GitHub Commit & Push Workflow

After completing any requested changes inside `D:\GhostAi`:

1. Verify quality checks pass in the Python 3.12 virtual environment before committing:
   - `.\.venv\Scripts\ruff.exe check src tests`
   - `.\.venv\Scripts\python.exe -m pytest -v`
2. Check `git status` and ensure no secrets or runtime artifacts (`.env`, `.env.*` other than `.env.example`, API keys, `.venv/`, `data/`, `logs/*.log`, `*.db`) are staged.
3. Stage, commit with a concise descriptive message, and push to `origin main` (`https://github.com/saumya3456j-user/GhostAI.git`) unless the user explicitly asks not to commit/push or tests fail.
