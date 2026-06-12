"""Export the OpenAPI schema without starting a server.

Usage: uv run python scripts/export_openapi.py [output_path]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from runsafe.api.app import create_app


def main() -> None:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/openapi.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    schema = create_app().openapi()
    output.write_text(json.dumps(schema, indent=2))
    print(f"OpenAPI {schema['info']['version']} schema -> {output}")


if __name__ == "__main__":
    main()
