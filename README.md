# RunSafe

Running injury-risk prediction API with a hybrid ML architecture and a
rule-based safety guardrail.

RunSafe predicts an athlete's injury risk from daily training logs using a
population-level **XGBoost foundational model**, refined per athlete by a
**personalized (N=1) PyTorch model**, explained with **SHAP**, and always
checked by an **ACWR guardrail** that can escalate — but never downgrade —
the model's risk assessment.

## Architecture

```mermaid
flowchart TB
    Client["Client / SDK<br/>(generated from OpenAPI)"]

    subgraph API["FastAPI  /api/v1"]
        MW["Middleware<br/>rate limit · CORS · security headers"]
        Routes["Routes<br/>users · logs · recommendations · health"]
        Err["RFC 9457 error handlers"]
    end

    subgraph Domain["Domain (pure logic)"]
        ACWR["ACWR math<br/>+ baseline backfill"]
        Guard["Guardrail<br/>escalate-only override"]
        Risk["RiskLevel<br/>canonical class order"]
    end

    subgraph ML["ML"]
        XGB["Foundational model<br/>XGBoost · multi:softprob"]
        N1["Personalized N=1 model<br/>PyTorch · pseudo-label distillation"]
        SHAP["SHAP explainer<br/>Tree / Deep"]
    end

    subgraph Data["Persistence"]
        Repo["Repositories"]
        DB[("SQLite / any SQLAlchemy URL<br/>Alembic migrations")]
        Cache[("Cache<br/>in-memory TTL or Redis")]
        Artifacts[("Model artifacts<br/>pipeline.pkl · n1_weights/*.pt")]
    end

    Client --> MW --> Routes
    Routes --> Err
    Routes --> Repo --> DB
    Routes --> Cache
    Routes --> XGB
    XGB --> N1
    XGB & N1 --> SHAP
    Routes --> Guard
    Guard --> ACWR
    XGB & N1 --> Risk
    XGB & N1 --> Artifacts
    Routes -. "every 5th log:<br/>background fine-tune" .-> N1
    SHAP -. persisted .-> DB
```

Deep dive: [ARCHITECTURE.md](ARCHITECTURE.md) ·
Recovery procedures: [docs/DISASTER_RECOVERY.md](docs/DISASTER_RECOVERY.md) ·
Audit (before/after): [docs/reports/AUDIT_REPORT.md](docs/reports/AUDIT_REPORT.md)

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12 (uv can install it).

```bash
uv sync --all-extras                  # install
uv run pre-commit install --hook-type pre-commit --hook-type pre-push --hook-type commit-msg

uv run runsafe seed                   # synthetic bootstrap data
uv run runsafe train                  # train the foundational model
uv run runsafe serve --reload         # http://127.0.0.1:8000/docs
```

Or with Docker (API + self-hosted Redis, restart policies, healthchecks):

```bash
docker compose up --build
docker compose --profile ops up -d    # adds the nightly backup service
```

## Using the API

```bash
# Register an athlete
curl -s -X POST localhost:8000/api/v1/users -H 'content-type: application/json' \
  -d '{"age": 34, "foot_morphology": "flat_arched",
       "medical_history": "History of knee problems", "average_weekly_mileage": 30}'

# Log today's run (weekly aggregates are derived server-side)
curl -s -X POST localhost:8000/api/v1/users/1/logs -H 'content-type: application/json' \
  -d '{"distance_km": 8.5, "average_rpe": 6, "max_pain_score": 1}'

# Safety-checked recommendation with SHAP explanation (try Accept-Language: es)
curl -s localhost:8000/api/v1/users/1/recommendation
```

Interactive documentation lives at `/docs` (OpenAPI at `/openapi.json`).
Generate typed client SDKs (TypeScript + Python): `scripts/generate_sdk.sh`.

## Configuration

All settings are environment variables validated at startup — see
[.env.example](.env.example). Highlights: `RUNSAFE_DATABASE_URL` (any
SQLAlchemy backend), `RUNSAFE_REDIS_URL` (optional cache), `RUNSAFE_CORS_ORIGINS`
(explicit origins; `*` is rejected), `RUNSAFE_RATE_LIMIT`, `RUNSAFE_SENTRY_DSN`
(optional telemetry), `RUNSAFE_ACWR_THRESHOLD`.

## Development

| Task              | Command                                  |
| ----------------- | ---------------------------------------- |
| Tests + coverage  | `uv run pytest`                          |
| Lint / format     | `uv run ruff check` / `uv run ruff format` |
| Type-check        | `uv run mypy`                            |
| Migrations        | `uv run runsafe db revision -m "..."` / `uv run runsafe db upgrade` |
| New API route     | `uv run runsafe scaffold route <name>`   |
| ACWR simulation   | `uv run runsafe simulate`                |
| Benchmark         | `uv run python scripts/benchmark.py`     |
| Backup / restore  | `scripts/backup.sh` / `scripts/restore.sh` |

Commits follow [Conventional Commits](https://www.conventionalcommits.org)
(enforced by a commit-msg hook); releases, versioning, and the changelog are
automated by python-semantic-release on `main`. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Project layout

```
src/runsafe/
├── api/            FastAPI app factory, middleware, DI, routes
├── schemas/        request/response models (validation bounds)
├── domain/         pure logic: risk encoding, ACWR, guardrail
├── ml/             features, XGBoost, N=1 PyTorch, SHAP, synthetic data
├── db/             ORM models, lazy engine, repositories
├── cache/          TTL cache (in-memory / Redis)
├── observability/  structured JSON logging, optional Sentry
├── config.py       validated settings (RUNSAFE_* env)
├── i18n.py         message catalog (English default)
└── cli.py          serve · train · seed · simulate · db · scaffold
```

## License

[MIT](LICENSE)
