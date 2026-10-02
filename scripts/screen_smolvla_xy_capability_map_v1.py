#!/usr/bin/env python3

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = (
    ROOT
    / "scripts/screen_smolvla_xy_v1.py"
)


def load_module():
    spec = (
        importlib.util
        .spec_from_file_location(
            "screen_smolvla_xy_original",
            ORIGINAL,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Could not load {ORIGINAL}"
        )

    module = (
        importlib.util
        .module_from_spec(spec)
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    return module


def load_fixture(path):
    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if isinstance(
        payload,
        list,
    ):
        variations = payload
    elif (
        isinstance(
            payload,
            dict,
        )
        and isinstance(
            payload.get("variations"),
            list,
        )
    ):
        variations = payload[
            "variations"
        ]
    else:
        raise RuntimeError(
            "Unsupported variation fixture."
        )

    return variations


def main():
    parser = argparse.ArgumentParser(
        add_help=False
    )

    parser.add_argument(
        "--variation-fixture",
        type=Path,
        required=True,
    )

    wrapper_args, remaining = (
        parser.parse_known_args()
    )

    fixture = (
        wrapper_args
        .variation_fixture
        .resolve()
    )

    variations = load_fixture(
        fixture
    )

    original = load_module()

    old_load_base = (
        original.load_base_module
    )

    def patched_load_base():
        base = old_load_base()

        old_load_generator = (
            base.load_generator_module
        )

        def patched_load_generator():
            gen = (
                old_load_generator()
            )

            gen.load_variations = (
                lambda:
                    copy.deepcopy(
                        variations
                    )
            )

            return gen

        base.load_generator_module = (
            patched_load_generator
        )

        return base

    original.load_base_module = (
        patched_load_base
    )

    sys.argv = [
        sys.argv[0],
        *remaining,
    ]

    original.main()


if __name__ == "__main__":
    main()
