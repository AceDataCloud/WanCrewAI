# CrewAI toolkit

Use an isolated checkout. The repository owns one standalone Python distribution with typed CrewAI tools. Keep credentials outside tool arguments and use controlled transport fixtures for tests. Run `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`, and `uv build` before opening a PR. Verify published artifacts separately from official CrewAI listing status.
