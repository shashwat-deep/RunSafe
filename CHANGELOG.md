# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); from
v1.0.0 onward, entries are generated automatically by
[python-semantic-release](https://python-semantic-release.readthedocs.io/)
from [Conventional Commits](https://www.conventionalcommits.org).

<!-- version list -->

## v1.0.0 (2026-06-12) — Core modernization

### Breaking

- API redesigned as resource-oriented v1 under `/api/v1`
  (`POST /users`, `POST /users/{id}/logs`, `GET /users/{id}/recommendation`,
  `GET /users/{id}/stats`, `GET /users/{id}/explanations`); legacy
  endpoints (`/init_user`, `/log_training`, `POST /get_recommendation`,
  `/user_stats`, `/explainability_history`) removed
- Daily logs record the day's actual run (`distance_km`, 1 log/day/user);
  weekly aggregates derived server-side
- Installation via `uv sync` (pyproject + lockfile) replaces
  `requirements.txt`; Python ≥ 3.12
- Model artifacts must be retrained (`runsafe seed && runsafe train`):
  class encoding is now explicit (Low=0, Medium=1, High=2)

### Added

- Real prediction pipeline (XGBoost → optional per-athlete N=1 model →
  ACWR guardrail → SHAP), replacing hardcoded responses
- Working N=1 background fine-tuning with pseudo-label distillation and
  persisted inference scaling
- Persisted, queryable explanation history
- Security: validated CORS, rate limiting, security headers/CSP/HSTS,
  RFC 9457 errors, input bounds + DB check constraints
- i18n catalog (English default, Spanish demo) with `Accept-Language`
  negotiation
- Caching layer (in-memory TTL / Redis) with write invalidation
- Alembic migrations; composite DB indexes; UTC-aware timestamps
- Typer CLI: `serve`, `train`, `seed`, `simulate`, `db`, `scaffold route`
- 62-test suite (94% line coverage), strict mypy, ruff
- Multi-stage Docker build, compose stack (API + Redis + backup), systemd
  units with self-healing restart policies
- CI (lint, types, test matrix 3.12–3.14, vulnerability + license audits,
  container build), automated releases, AI code review workflow
- Backup/restore scripts with checksums and retention; disaster-recovery
  runbook
- Structured JSON logging (fixed silently-dropped log fields); optional
  Sentry telemetry

### Fixed

- Cross-component risk-label mismatch (alphabetical LabelEncoder vs assumed
  severity order) that made SHAP explain the wrong class
- All users sharing a single personalized-model weights file
- API-created logs missing the derived fields training depends on (real
  user data was silently discarded by `dropna`)
- ACWR baseline backfill disabled by zero-filled load series
- Legacy test suite shipped with an assertion its own implementation could
  never satisfy (`test_new_user_backfilling`)
- Internal exception details leaking through HTTP 500 responses
- Import-time engine creation and DDL side effects

## Pre-1.0 (April 2026)

Legacy prototype: single-directory FastAPI app with mocked pipeline stages,
committed binaries, and no packaging metadata. Preserved at the
`pre-modernization baseline` commit.
