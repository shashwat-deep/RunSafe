# Disaster Recovery & Rollback Plan

Last reviewed: 2026-06-12. Drill cadence: quarterly (run §6 against a
scratch environment).

## 1. What must survive

| Asset | Location | Backup mechanism | Loss tolerance |
| ----- | -------- | ---------------- | -------------- |
| Database (users, logs, explanations) | `run_safe.db` (or `RUNSAFE_DATABASE_URL`) | `scripts/backup.sh` nightly (systemd timer / compose `ops` profile / cron) | ≤ 24 h (RPO) |
| Foundational model + metadata | `models/xgboost_pipeline.pkl`, `models/xgboost_metadata.json` | Included in backup tarball; also **regenerable** from the DB via `runsafe train` | Zero (regenerable) |
| Personalized N=1 weights | `models/n1_weights/user_*.pt` | Included in backup tarball; regenerated automatically every Nth athlete log | ≤ 24 h, self-healing |
| Configuration | `.env` (never committed) | Operator secret store; `.env.example` documents the full schema | Zero (re-derivable) |
| Code & infrastructure | git remote | GitHub; every release tagged `vX.Y.Z` | Zero |

Logs (`logs/`) are operational telemetry, not state — excluded by design.

## 2. Recovery targets

- **RPO** (max data loss): 24 hours — one backup cycle.
- **RTO** (time to restore service): < 30 minutes from a healthy backup.

## 3. Failure scenarios → procedures

### 3.1 Process crash / hang
Self-healing handles it: systemd `Restart=always` (3 s backoff) or Docker
`restart: unless-stopped` + healthcheck. Investigate via
`journalctl -u runsafe` / `docker compose logs api` and Sentry if enabled.

### 3.2 Corrupted or lost database
```bash
systemctl stop runsafe            # or: docker compose stop api
scripts/restore.sh /var/backups/runsafe/runsafe-<latest>   # verifies SHA256, keeps a pre-restore copy
systemctl start runsafe
curl -fsS localhost:8000/health   # liveness + db + model check
```

### 3.3 Lost/incompatible model artifacts (no backup needed)
```bash
uv run runsafe train              # retrains from the database
systemctl restart runsafe
```
The API stays up without a model (recommendation endpoint returns 503
problem details; everything else functions) — loading is fail-soft.
Stale N=1 weights regenerate per athlete on their next 5th log; deleting
`models/n1_weights/` is always safe.

### 3.4 Bad deployment (regression in a release)
```bash
# Containers: redeploy the previous image tag
docker compose pull api && docker compose up -d api   # after pinning previous vX.Y.Z

# Bare metal:
git checkout v<previous>
uv sync --frozen && systemctl restart runsafe
```
Schema rollback, only if the bad release migrated:
`uv run python -m alembic downgrade -1` **after** restoring code that
matches the older schema. Migrations are kept reversible; verify the
`downgrade()` body before relying on it.

### 3.5 Full host loss
1. Provision host (or container runtime); install uv.
2. `git clone … && git checkout v<latest>` ; `uv sync --frozen --no-dev`.
3. Restore `.env` from the secret store.
4. `scripts/restore.sh` from the newest off-host backup.
5. `uv run runsafe db upgrade` (no-op if the backup is current).
6. Start service; verify `/health` and one end-to-end recommendation.

> Backups must be shipped off-host (rsync/object storage) by the operator;
> `backup.sh` writes locally and rotates, it does not replicate.

## 4. Rollback decision matrix

| Symptom | First move | Rollback target |
| ------- | ---------- | --------------- |
| 5xx spike after deploy | Redeploy previous release tag | Code only |
| Wrong predictions after retrain | Restore `models/` from last backup (or retrain at a known-good commit) | Artifacts only |
| Migration failure mid-upgrade | `alembic downgrade -1`, redeploy previous tag | Code + schema |
| Data corruption discovered late | Restore DB to last good backup; accept RPO loss; replay what clients can resubmit | Data |

## 5. Git-level rollback map

The modernization is structured as audited milestone commits on
`refactor/core-modernization`; the pre-modernization system is preserved
intact at the root commit (`chore: import legacy RunSafe codebase`).
`git revert` of a milestone commit (or `git checkout <tag> -- path`) gives
surgical rollback of any layer.

## 6. Restore drill (quarterly)

```bash
tmp=$(mktemp -d)
RUNSAFE_DATABASE_URL="sqlite:///$tmp/drill.db" scripts/restore.sh /var/backups/runsafe/runsafe-<latest>
RUNSAFE_DATABASE_URL="sqlite:///$tmp/drill.db" uv run runsafe serve --port 8765 &
curl -fsS localhost:8765/health && kill %1
```
A drill that has not been run is a backup strategy that does not exist.
