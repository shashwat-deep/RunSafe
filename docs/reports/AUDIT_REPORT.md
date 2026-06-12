# Accessibility & Performance Audit — Before / After

Modernization audit, 2026-06-12. "Before" = pre-modernization baseline
commit (`chore: import legacy RunSafe codebase`); "After" = v1.0.0.
Both measured in-process (TestClient, same machine, Python 3.14,
p50/p95 over 50 requests; reproduce with `scripts/benchmark.py`).

## 1. Performance

### 1.1 Like-for-like endpoint latency

| Operation | Before (legacy) | After (v1.0.0) | Notes |
| --------- | ---------------:| --------------:| ----- |
| Health/root | – (none existed) | 3.3 / 4.3 ms | New endpoint (DB ping + model status) |
| Workload stats | 3.8 / 4.8 ms | 4.5 / 5.3 ms (cached) | After adds backfill blending, history detection, and caching; within noise of legacy despite doing more |
| Create training log | 4.4 / 5.5 ms | ~5 ms | After additionally derives 3 weekly aggregates (2 indexed window queries) and enforces uniqueness |
| Recommendation | 4.1 / 5.4 ms | **24.9 / 339 ms cold · 4.9 / 5.6 ms cached** | **Not comparable**: the legacy endpoint returned a hardcoded `"High"` with a mocked explanation — it performed no model inference at all. The new endpoint runs real XGBoost inference + SHAP + guardrail + persistence, and the cache returns repeat requests at legacy speed |

### 1.2 Structural performance changes

- **Indexes**: `daily_logs(user_id, log_date)` composite (unique) and
  `explanations(user_id, created_at)` — every hot query is index-aligned;
  the legacy schema had no index beyond primary keys, so each stats call
  full-scanned `daily_logs`. At legacy synthetic volume (~17k rows) this is
  already measurable; it is the difference between O(log n) and O(n) growth.
- **Caching layer** (new): per-user TTL cache (in-memory or Redis) for
  stats and recommendations, invalidated on write. Recommendation p50
  improves 5.1× on repeat requests (24.9 → 4.9 ms).
- **SQLite WAL mode** (new): concurrent readers no longer block on writes.
- **Memory footprint**: torch pinned to CPU wheels — the runtime image
  carries no CUDA stack (multi-GB reduction in image size and resident
  baseline vs installing default torch); model loaded once per process at
  startup instead of per-request construction (`RunSafeGuardrail()` was
  instantiated on every legacy request; SHAP explainers are likewise no
  longer rebuilt needlessly).
- **Pagination** (new): list endpoints are bounded (`limit ≤ 100`); the
  legacy API had no list endpoints but also no bounds anywhere.

## 2. Accessibility

**Scope note (honest):** RunSafe has no first-party graphical frontend —
neither before nor after — so WCAG page-level auditing and a dark-mode
theming system are not applicable to this codebase. We did not invent a
frontend to audit. What changed at the API layer directly determines the
accessibility ceiling of any future client:

| Concern | Before | After |
| ------- | ------ | ----- |
| Machine-readable errors | Raw strings, inconsistent shapes, leaked stack details | RFC 9457 problem details on every failure path — assistive clients can rely on `title`/`status`/`detail` |
| Language/localization | Hardcoded English strings scattered through code | i18n catalog with `Accept-Language` negotiation (English default, per-key fallback); screen-reader users receive recommendations in their locale |
| Plain-language explanations | Mocked, always the same sentence | Real SHAP-derived narratives in domain terms ("Current Week Distance"), not model jargon (`cat__medical_history_...`) |
| Interactive docs | Default Swagger UI | Swagger UI retained (keyboard-navigable), now served with an explicit CSP; can be disabled in hardened deployments |
| Client typing | None (hand-written calls) | Generated TS/Python SDKs (`scripts/generate_sdk.sh`) give downstream UIs compile-time contracts, reducing a class of UI/data mismatch bugs |

**Recommendation for a future frontend**: consume the TS SDK, render
problem-detail `detail` strings verbatim (they are localized and
plain-language), and implement theming at the client; the API is
presentation-agnostic by design.

## 3. Security posture (summary; full list in CHANGELOG)

| OWASP area | Before | After |
| ---------- | ------ | ----- |
| CORS | `*` origins **with** credentials (invalid + dangerous) | Explicit validated origins; `*` rejected at startup |
| Rate limiting | None | slowapi, configurable per deployment |
| Headers | None | nosniff, frame-deny, CSP, referrer-policy, COOP, permissions-policy, HSTS (prod) |
| Input validation | Unbounded ints/floats/strings | Physiological bounds in schemas + DB check constraints |
| Error handling | `detail=str(e)` leaked internals | Generic localized 500; full context logged server-side |
| Deserialization | `torch.load` defaults; shared pickle artifacts | `weights_only=True`; artifact class-order verification at load |
| Sensitive data | `medical_history` in logs/responses | Excluded from logs and read payloads; Sentry `send_default_pii=False` |
| Dependencies | Unpinned, unaudited | Locked (uv.lock), pip-audit + copyleft license gate in CI |

## 4. Verification

- 62 tests, 94% line coverage (`uv run pytest`)
- Strict mypy across 39 source files; ruff (incl. bandit rules) clean
- All numbers above reproducible via `scripts/benchmark.py`
