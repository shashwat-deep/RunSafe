#!/usr/bin/env bash
# Restore a RunSafe backup created by scripts/backup.sh.
#
# Usage: scripts/restore.sh <backup_dir>   (e.g. backups/runsafe-20260612T030000Z)
# Stops nothing by itself — stop the service first, restore, then restart.
set -euo pipefail

SOURCE="${1:?usage: restore.sh <backup_dir>}"
DATABASE_URL="${RUNSAFE_DATABASE_URL:-sqlite:///./run_safe.db}"
MODEL_DIR="${RUNSAFE_MODEL_DIR:-models}"

case "${DATABASE_URL}" in
  sqlite:///*) DB_PATH="${DATABASE_URL#sqlite:///}" ;;
  *)
    echo "Non-SQLite database; restore with the backend's native tooling." >&2
    exit 2
    ;;
esac

( cd "${SOURCE}" && sha256sum -c SHA256SUMS )

if [ -f "${DB_PATH}" ]; then
  cp "${DB_PATH}" "${DB_PATH}.pre-restore.$(date -u +%s)"
  echo "existing database preserved as ${DB_PATH}.pre-restore.*"
fi
cp "${SOURCE}/run_safe.db" "${DB_PATH}"

if [ -f "${SOURCE}/models.tar.gz" ]; then
  tar -xzf "${SOURCE}/models.tar.gz" -C "$(dirname "${MODEL_DIR}")"
fi

echo "restore complete from ${SOURCE}"
