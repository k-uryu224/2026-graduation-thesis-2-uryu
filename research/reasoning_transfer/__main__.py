"""Offline schema validator CLI."""
import argparse
import json
from pathlib import Path
from .validation import KINDS, validate, validate_episode


def main():
    parser = argparse.ArgumentParser(description="Validate data contracts only (no VLA or LIBERO)")
    parser.add_argument("kind", choices=(*KINDS, "episode"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    data = json.loads(args.file.read_text(encoding="utf-8"))
    if args.kind == "episode":
        validate_episode(data["trial"],data["calls"],data["steps"],data["outcome"])
    else:
        validate(args.kind, data)
    print("STEP34_1_RECORD_VALIDATION_OK")


if __name__ == "__main__":
    main()
