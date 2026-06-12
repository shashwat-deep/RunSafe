#!/usr/bin/env bash
# Generate type-safe API client SDKs from the OpenAPI schema.
#   - TypeScript (openapi-typescript: types for use with openapi-fetch)
#   - Python (openapi-python-client: full typed client)
#
# Usage: scripts/generate_sdk.sh [output_dir]   (default: sdk/)
# Requires: uv (always), npx (for the TypeScript SDK; skipped if absent)
set -euo pipefail

OUT="${1:-sdk}"
SCHEMA="${OUT}/openapi.json"
mkdir -p "${OUT}"

uv run python scripts/export_openapi.py "${SCHEMA}"

if command -v npx >/dev/null 2>&1; then
  mkdir -p "${OUT}/typescript"
  npx --yes openapi-typescript "${SCHEMA}" --output "${OUT}/typescript/runsafe-api.d.ts"
  echo "TypeScript types -> ${OUT}/typescript/runsafe-api.d.ts (pair with openapi-fetch)"
else
  echo "npx not found; skipping TypeScript SDK" >&2
fi

rm -rf "${OUT}/python"
uvx openapi-python-client generate \
  --path "${SCHEMA}" \
  --output-path "${OUT}/python" \
  --meta uv
echo "Python client -> ${OUT}/python"
