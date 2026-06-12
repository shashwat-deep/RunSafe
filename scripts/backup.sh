#!/usr/bin/env bash
# RunSafe backup: database (online-safe) + trained model artifacts.
#
# Usage:   scripts/backup.sh [backup_dir]
# Env:     RUNSAFE_DATABASE_URL (sqlite URLs only; other backends should use
#          their native tooling, e.g. pg_dump), RUNSAFE_MODEL_DIR,
#          BACKUP_RETENTION (number of backups to keep, default 14)
#
# Schedule (cron):     0 3 * * *  /opt/runsafe/scripts/backup.sh /var/backups/runsafe
# Schedule (systemd):  see deploy/runsafe-backup.timer
set -euo pipefail

BACKUP_DIR="${1:-backups}"
RETENTION="${BACKUP_RETENTION:-14}"
DATABASE_URL="${RUNSAFE_DATABASE_URL:-sqlite:///./run_safe.db}"
MODEL_DIR="${RUNSAFE_MODEL_DIR:-models}"
PYTHON="${PYTHON:-python3}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TARGET="${BACKUP_DIR}/runsafe-${STAMP}"

case "${DATABASE_URL}" in
  sqlite:///*) DB_PATH="${DATABASE_URL#sqlite:///}" ;;
  *)
    echo "Non-SQLite database (${DATABASE_URL%%:*}); use the backend's native backup tooling." >&2
    exit 2
    ;;
esac

mkdir -p "${TARGET}"

# Online-safe snapshot via the SQLite backup API (consistent even mid-write)
"${PYTHON}" - "${DB_PATH}" "${TARGET}/run_safe.db" <<'PY'
import sqlite3
import sys

source_path, dest_path = sys.argv[1], sys.argv[2]
source = sqlite3.connect(source_path)
dest = sqlite3.connect(dest_path)
with dest:
    source.backup(dest)
dest.close()
source.close()
print(f"database snapshot -> {dest_path}")
PY

# Model artifacts: foundational pipeline + per-user N=1 weights
if [ -d "${MODEL_DIR}" ]; then
  tar -czf "${TARGET}/models.tar.gz" -C "$(dirname "${MODEL_DIR}")" "$(basename "${MODEL_DIR}")"
  echo "model artifacts -> ${TARGET}/models.tar.gz"
fi

sha256sum "${TARGET}"/* > "${TARGET}/SHA256SUMS"

# Rotate: keep the newest ${RETENTION} backups
ls -1dt "${BACKUP_DIR}"/runsafe-* 2>/dev/null | tail -n "+$((RETENTION + 1))" | xargs -r rm -rf

echo "backup complete: ${TARGET}"
