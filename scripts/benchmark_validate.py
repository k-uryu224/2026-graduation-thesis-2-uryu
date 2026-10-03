#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(
    __file__
).resolve().parents[1]

sys.path.insert(
    0,
    str(
        ROOT / "src"
    ),
)

from so101_vla_response.benchmark import (
    validate_benchmark,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "manifest",
        type=Path,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    summary = validate_benchmark(
        args.manifest
    )

    print(
        "BENCHMARK VALIDATION PASSED"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
