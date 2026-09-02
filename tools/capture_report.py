#!/usr/bin/env python3
"""Summarize a JSONL NVX capture without printing captured binary contents."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def report(path: Path, check_files: bool = False) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    events = collections.Counter(row.get("event", "unknown") for row in rows)
    result = {
        "capture": str(path),
        "events": dict(sorted(events.items())),
        "modules": [
            {
                "token": row.get("token"),
                "data_size": row.get("data_size"),
                "capture_file": row.get("capture_file", ""),
            }
            for row in rows
            if row.get("event") == "module"
        ],
        "functions": [
            {"token": row.get("token"), "module": row.get("module"), "name": row.get("name")}
            for row in rows
            if row.get("event") == "function"
        ],
        "launches": [
            {
                "sequence": row.get("sequence"),
                "function": row.get("function"),
                "function_name": row.get("function_name", ""),
                "execution": row.get("execution", ""),
                "grid": row.get("grid"),
                "block": row.get("block"),
                "shared_memory": row.get("shared_memory"),
                "param_count": row.get("param_count"),
                "extra_count": row.get("extra_count"),
                "params_size": row.get("params_size", 0),
                "params_file": row.get("params_file", ""),
            }
            for row in rows
            if row.get("event") == "launch"
        ],
    }
    if check_files:
        files = []
        for row in rows:
            value = row.get("capture_file") or row.get("params_file")
            if value:
                candidate = Path(value)
                files.append({"path": str(candidate), "exists": candidate.is_file(), "size": candidate.stat().st_size if candidate.is_file() else 0})
        result["captured_files"] = files
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--check-files", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(report(args.capture, args.check_files), indent=2, sort_keys=True))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"capture_report: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
