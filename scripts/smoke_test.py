from __future__ import annotations

import json
import urllib.request
from pathlib import Path


def main() -> None:
    payload = Path("data/sample/example_request.json").read_text(encoding="utf-8").encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:8001/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=10) as response:
        body = json.loads(response.read().decode("utf-8"))

    print(json.dumps(body, indent=2))


if __name__ == "__main__":
    main()

