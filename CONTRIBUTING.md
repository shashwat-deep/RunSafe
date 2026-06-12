# Contributing to RunSafe

Thanks for contributing! This project optimizes for a small, sharp toolchain
and a short feedback loop.

## Setup

```bash
uv sync --all-extras
uv run pre-commit install --hook-type pre-commit --hook-type pre-push --hook-type commit-msg
uv run runsafe seed && uv run runsafe train   # local data + model
```

## Workflow

1. Branch from `main` (`feat/...`, `fix/...`, `docs/...`).
2. Make your change. Read [ARCHITECTURE.md](ARCHITECTURE.md) first — pull
   requests are held to it (including by the AI review workflow).
3. `uv run pytest` — new behavior needs tests; changed behavior needs
   updated tests.
4. Commit using [Conventional Commits](https://www.conventionalcommits.org)
   (enforced by the commit-msg hook). The commit type drives automated
   semantic versioning and the changelog:
   - `feat:` → minor, `fix:`/`perf:` → patch,
     `feat!:`/`BREAKING CHANGE:` → major.
5. Push (the pre-push hook runs mypy + the test suite) and open a PR.

## Quality gates (all enforced in CI)

| Gate | Command |
| ---- | ------- |
| Formatting | `uv run ruff format --check src tests` |
| Lint + security rules | `uv run ruff check src tests` |
| Strict typing | `uv run mypy` |
| Tests + coverage | `uv run pytest` |
| Vulnerabilities | `uvx pip-audit` (CI) |
| Licenses | copyleft gate (CI) — new dependencies must be permissively licensed |

## Things that will get your PR bounced

- Class indices hardcoded anywhere other than `runsafe.domain.risk`
- Feature names defined outside `runsafe.ml.features`
- SQL outside `db/repositories.py`
- User-facing strings not in `runsafe/i18n.py`
- `os.environ` reads outside `runsafe/config.py`
- Schema changes without an Alembic revision
- Logging `medical_history` or other sensitive fields

## Adding scaffolded components

`uv run runsafe scaffold route <name>` generates a conforming route module
and test; register the router in `src/runsafe/api/app.py`.
