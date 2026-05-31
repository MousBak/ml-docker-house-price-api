from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def main() -> int:
    port = os.getenv("PORT", "8001")
    url = f"http://127.0.0.1:{port}/health"

    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return 0 if response.status == 200 and payload.get("status") == "ok" else 1
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return 1


if __name__ == "__main__":
    sys.exit(main())

