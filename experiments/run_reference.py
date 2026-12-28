#!/usr/bin/env python3
"""S1 reference: exact published float32 allocation bytes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import write_report  # noqa: E402

from evalfootprint.schema import published_reference  # noqa: E402


def main() -> int:
    reference = published_reference()
    path = write_report("reference.json", reference)
    print(json.dumps(reference, sort_keys=True) + f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
