# RunSafe Architecture

This document explains the design patterns applied during the 2026
modernization, the contracts that hold the system together, and the
reasoning behind the major decisions. Read it before changing anything
load-bearing; the AI review workflow holds pull requests to it.

## 1. Architectural style

RunSafe is a **single modular service** (a "modulith") following a layered,
ports-and-adapters–inspired architecture. Hexagonal vocabulary maps onto the
packages like this:

| Hexagonal concept    | RunSafe package                | Notes |
| -------------------- | ------------------------------ | ----- |
| Domain core          | `runsafe.domain`               | Pure functions/dataclasses. No I/O, no framework imports, fully unit-testable. |
| Application services | `runsafe.ml.predictor`, route handlers | Orchestrate domain + adapters per use case. |
| Inbound adapter      | `runsafe.api`, `runsafe.cli`   | HTTP (FastAPI) and operational (typer) entry points. |
| Outbound adapters    | `runsafe.db`, `runsafe.cache`, `runsafe.ml` artifacts, `runsafe.observability` | SQLAlchemy repositories, TTL/Redis cache, joblib/torch artifact stores, loguru/Sentry. |
| Configuration port   | `runsafe.config`               | Validated `RUNSAFE_*` environment settings; the only module allowed to read the environment. |

Dependency rule: **api → (domain, ml, db, cache) → config**; `domain`
imports nothing from the outer layers. `schemas` is shared vocabulary
between the API boundary and clients (it never leaks ORM types).

Patterns in use:

- **Repository pattern** (`db/repositories.py`) — every SQL query in the
  system lives here, keeping query shapes aligned with the indexes declared
  on the models.
- **Dependency injection** via FastAPI `Depends` (`api/deps.py`) — sessions,
  cache, predictor, locale, and pagination are injected; tests override
  through environment + factory, not monkeypatching internals.
- **Application factory + lifespan** (`api/app.py`) — no import-time side
  effects anywhere in the package (the legacy code created its engine and
  emitted DDL on import).
- **Strategy** for caching (`cache/backend.py`) — `CacheBackend` protocol
  with in-memory TTL and Redis implementations chosen by configuration.
- **Domain-driven boundaries, not full DDD** — entities are thin ORM rows;
  the genuinely valuable invariants (class encoding, ACWR math, guardrail
  policy) are encoded as the domain layer. Aggregates/event sourcing would
  be ceremony at this size.

## 2. The contracts that must never drift

### 2.1 Risk-class encoding

`runsafe.domain.risk.CLASS_ORDER = (Low, Medium, High)` — index ∈ {0, 1, 2}
— is the **only** source of truth for class indices. Training encodes labels
with it, `predict_proba` columns follow it, the N=1 model's inputs/outputs
follow it, SHAP explanation targeting uses `RiskLevel.HIGH.class_index`,
and the artifact metadata records it (`FoundationalModel.load` refuses
artifacts whose recorded order differs).

> History: the legacy system let sklearn's `LabelEncoder` decide
> (alphabetical: High=0, Low=1, Medium=2) while every consumer assumed
> severity order — the SHAP module explained the *Medium* class believing
> it was *High*. This is why the contract is explicit and verified at load.

### 2.2 Feature schema

`runsafe.ml.features` defines the feature names and the builders used by
**both** training (`load_training_frame`) and serving
(`build_inference_frame`, `numeric_vector`). Any new feature must be added
there, nowhere else — train/serve skew was a class of legacy defect (the
API never built features at all).

### 2.3 Derived workload aggregates

A daily log records what actually happened (`distance_km`, RPE, pain).
`trailing_week_km`, `previous_week_km`, and `mileage_spike_pct` are
**derived server-side** in `DailyLogRepository.create` at write time.
Clients never supply aggregates.

## 3. The prediction pipeline

```
logs ──► features ──► XGBoost (multi:softprob) ──► probabilities [L, M, H]
                              │                          │
                              │      ┌───────────────────┘
                              ▼      ▼
                     N=1 model (if weights exist for the athlete)
                              │
                              ▼
                     risk level = argmax ──► ACWR guardrail ──► response
                              │                    │
                              ▼                    ▼
                       SHAP explanation     escalate-only override
                              └──────── persisted to `explanations` ───────┘
```

- **Foundational model**: sklearn `Pipeline` (StandardScaler + OneHotEncoder
  → XGBClassifier). Trained on synthetic, heuristically labelled data
  (`runsafe seed && runsafe train`); metrics and class order stored in
  `models/xgboost_metadata.json`.
- **Personalized (N=1) model**: a small MLP fine-tuned per athlete every
  `RUNSAFE_N1_TRAINING_INTERVAL` logs, in a FastAPI background task with its
  own DB session. Real athletes have no ground-truth injury labels, so
  targets are **pseudo-labels distilled from the foundational model**, with
  a 7-day-half-life recency weighting and rest-day interpolation (replay
  buffer). The min/max scaling fitted on the buffer is **persisted with the
  weights** so inference applies identical scaling (the legacy design had
  no way to scale at inference). Artifacts load with
  `torch.load(weights_only=True)` — never arbitrary pickles.
- **Guardrail** (`domain/guardrail.py`): if ACWR exceeds the threshold the
  decision escalates to High and the rule is reported. By construction it
  cannot downgrade an ML prediction — a safety property, unit-tested.
- **ACWR backfill** (`domain/acwr.py`): for athletes with < 28 days of
  history the chronic load blends their stated baseline, phasing out
  linearly. Callers passing zero-filled fixed-width series must pass
  `days_of_history` (see the docstring; there is a regression test).

## 4. API design

- Resource-oriented v1 under `/api/v1`: `users`, nested `logs`,
  `recommendation`, `explanations`. Reads are GETs (the legacy
  recommendation endpoint was a POST that mutated nothing).
- **Errors are RFC 9457 problem details** for every failure mode, with
  localized `detail` and zero internal leakage (unexpected exceptions log
  server-side with full context and return a generic message).
- **i18n**: user-facing strings are keys in `runsafe/i18n.py` (English
  default, per-key fallback); locale negotiated from `Accept-Language`.
- **Security**: validated CORS origins (`*` rejected at startup), slowapi
  rate limiting, security headers + CSP (relaxed only for `/docs`), HSTS in
  production, body validation with physiological bounds mirrored by DB
  check constraints, `medical_history` excluded from logs and read payloads.
- **Caching**: stats and recommendations cached per-user (and per-locale),
  invalidated by prefix on every new log. Cached recommendation responses
  do not re-persist explanations.

## 5. Data layer

- SQLAlchemy 2.0 typed ORM; engine and session factory created lazily from
  settings (`db/engine.py`), SQLite pragmas (WAL, foreign keys) applied per
  connection.
- Schema is owned by **Alembic** (`migrations/`, batch mode for SQLite);
  `Base.metadata.create_all` is reserved for tests and the `seed` bootstrap.
- Indexes match access paths: `(user_id, log_date)` unique + composite
  index on `daily_logs`; `(user_id, created_at)` on `explanations`.
- Works against any SQLAlchemy URL; SQLite is the self-hosted default.

## 6. Operations

- **Containers**: multi-stage uv build, CPU-only torch, non-root user,
  healthcheck, `/data` volume. Compose adds self-hosted Redis and an
  optional nightly-backup service; everything restarts `unless-stopped`.
- **Bare metal**: hardened systemd unit (`deploy/runsafe.service`,
  `Restart=always`, migrations on start) and a backup timer.
- **Backups**: `scripts/backup.sh` — online-consistent SQLite snapshot via
  the backup API + model artifact tarball + SHA256 manifest + retention.
  Restore drill in [docs/DISASTER_RECOVERY.md](docs/DISASTER_RECOVERY.md).
- **CI/CD**: ruff + strict mypy + pytest matrix (3.12–3.14) + pip-audit +
  copyleft license gate + container build; releases (semver, changelog,
  GitHub release) automated from Conventional Commits by
  python-semantic-release; AI review on every PR.
- **Observability**: structured JSON logs via loguru `bind()` (rotated,
  compressed); optional Sentry (`send_default_pii=False` — health data must
  never leave the system).

## 7. Decisions and trade-offs (ADR digest)

1. **No monorepo tooling** — one service, one package; workspace machinery
   would add cost with zero benefit. Revisit only if a real second package
   (e.g. a frontend) lands.
2. **No GraphQL gateway / BFF** — a single, small REST surface with one
   consumer profile; generated typed SDKs already give clients end-to-end
   types. A gateway would be pure overhead here.
3. **SQLite by default, Postgres-ready** — self-hosted, zero-ops, fits the
   write volume; everything goes through SQLAlchemy + Alembic so swapping
   `RUNSAFE_DATABASE_URL` to Postgres is a configuration change (plus that
   backend's native backup tooling).
4. **slowapi for rate limiting** — community standard for FastAPI despite
   slow upstream maintenance; verified against current starlette in tests.
   The custom-middleware fallback is documented in git history if it ever
   breaks.
5. **Pseudo-label distillation for N=1** — the honest version of the legacy
   stub: without ground-truth injury labels, the personalized model learns
   the foundational model's behavior on *this athlete's* data distribution.
   Its value is personalization of decision boundaries, not new label
   information; replacing pseudo-labels with real outcome labels is the
   single highest-leverage ML improvement available.
6. **No frontend was added** — a11y/theming requirements are not applicable
   to a headless API; the interactive `/docs` UI and the generated TS SDK
   are the front-end touchpoints. See the audit report for what was done
   instead.
7. **Python ≥ 3.12 floor** — set by shap 0.52 (abi3 cp312); local and CI
   reference interpreter is 3.14.

## 8. Extending the system

- New endpoint: `uv run runsafe scaffold route <name>` generates a route
  module + test wired to the conventions, then register the router in
  `api/app.py`.
- New feature column: add to `runsafe.ml.features`, create an Alembic
  revision, retrain (`runsafe train` bumps artifact metadata).
- New locale: add a catalog dict in `i18n.py`; missing keys fall back to
  English per-key.
- New cache backend: implement the `CacheBackend` protocol and wire it in
  `build_cache`.
