#!/usr/bin/env python3

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

MODEL_SPECS = {
    "smolvla": {
        "screen_script":
            ROOT / "scripts/screen_smolvla_xy_v1.py",
        "checkpoint":
            ROOT
            / "outputs/train/smolvla_baseline_dense_x_v2"
            / "checkpoints/030000/pretrained_model",
    },
    "pi05": {
        "screen_script":
            ROOT / "scripts/screen_pi05_xy_v1.py",
        "checkpoint":
            ROOT
            / "outputs/train/pi05_teacher_dense_x_v2"
            / "checkpoints/030000/pretrained_model",
    },
}

POSITIONS = [
    ("x_m005", 0.235),
    ("nominal", 0.240),
    ("x_p005", 0.245),
]

DEFAULT_VARIATIONS = [
    f"v{i:02d}"
    for i in range(20)
]

DEFAULT_SEEDS = [
    32026091,
    32026092,
    32026093,
    32026094,
    32026095,
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=sorted(MODEL_SPECS),
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--variation-ids",
        nargs="+",
        default=DEFAULT_VARIATIONS,
    )

    parser.add_argument(
        "--noise-seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
    )

    parser.add_argument(
        "--object-xs",
        type=float,
        nargs="+",
        default=[
            x for _, x in POSITIONS
        ],
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)

    return h.hexdigest()


def sha256_array(array):
    arr = np.ascontiguousarray(
        np.asarray(array)
    )

    return hashlib.sha256(
        arr.tobytes()
    ).hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Could not load {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


def position_id(object_x):
    for name, expected_x in POSITIONS:
        if math.isclose(
            float(object_x),
            expected_x,
            abs_tol=1e-12,
        ):
            return name

    raise RuntimeError(
        f"Unexpected object x: {object_x}"
    )


class InitialChunkCaptured(Exception):
    """Internal control-flow signal after the first action chunk."""

    pass


class CapturePostprocessor:
    def __init__(self, inner):
        self.inner = inner
        self.processed = None
        self.call_count = 0

    def reset(self):
        return self.inner.reset()

    def __call__(self, value):
        output = self.inner(value)

        self.call_count += 1

        if self.processed is not None:
            raise RuntimeError(
                "Postprocessor was called more than once "
                "before initial-chunk extraction stopped."
            )

        self.processed = (
            output.detach()
            .cpu()
            .clone()
        )

        # Stop the reused frozen rollout immediately after
        # the first postprocessed action chunk is available.
        #
        # This occurs before:
        #   - active_chunk execution
        #   - actuator clipping for execution
        #   - physics.step(...)
        #   - success evaluation
        #   - final-time validation
        #
        # The exception is caught only by the extractor.
        raise InitialChunkCaptured()

    def __getattr__(self, name):
        return getattr(
            self.inner,
            name,
        )


def main():
    args = parse_args()

    spec = MODEL_SPECS[
        args.model
    ]

    screen_path = (
        spec["screen_script"]
        .resolve()
    )

    checkpoint = (
        args.checkpoint.resolve()
        if args.checkpoint is not None
        else spec["checkpoint"].resolve()
    )

    output_dir = (
        args.output_dir.resolve()
    )

    if not screen_path.is_file():
        raise RuntimeError(
            f"Missing screen script: {screen_path}"
        )

    if not checkpoint.is_dir():
        raise RuntimeError(
            f"Missing checkpoint: {checkpoint}"
        )

    if output_dir.exists():
        if args.overwrite:
            shutil.rmtree(
                output_dir
            )
        else:
            raise RuntimeError(
                f"Output already exists: {output_dir}"
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    internal_output = (
        output_dir
        / "_screen_internal"
    )

    runtime_log = (
        output_dir
        / "extractor_runtime.log"
    )

    raw_csv = (
        output_dir
        / "raw_action_chunks.csv"
    )

    manifest_csv = (
        output_dir
        / "condition_manifest.csv"
    )

    metadata_json = (
        output_dir
        / "metadata.json"
    )

    screen = load_module(
        screen_path,
        (
            "x_action_response_screen_"
            + args.model
        ),
    )

    original_run_rollout = (
        screen.run_rollout
    )

    action_rows = []
    manifest_rows = []

    def patched_run_rollout(
        *positional,
        **kwargs,
    ):
        if positional:
            raise RuntimeError(
                "Expected keyword-only run_rollout call."
            )

        policy = kwargs[
            "policy"
        ]

        original_postprocessor = kwargs[
            "postprocessor"
        ]

        ctrl_ranges = np.asarray(
            kwargs["ctrl_ranges"],
            dtype=np.float64,
        )

        if ctrl_ranges.shape != (6, 2):
            raise RuntimeError(
                "Unexpected ctrl_ranges shape: "
                f"{ctrl_ranges.shape}"
            )

        capture_pp = (
            CapturePostprocessor(
                original_postprocessor
            )
        )

        captured = {
            "noise": None,
            "raw_chunk": None,
        }

        original_predict = (
            policy.predict_action_chunk
        )

        def capture_predict(
            batch,
            *,
            noise=None,
            **predict_kwargs,
        ):
            if noise is None:
                raise RuntimeError(
                    "Expected explicit fixed noise."
                )

            if captured[
                "noise"
            ] is None:
                captured[
                    "noise"
                ] = (
                    noise.detach()
                    .cpu()
                    .clone()
                )

            result = original_predict(
                batch,
                noise=noise,
                **predict_kwargs,
            )

            if captured[
                "raw_chunk"
            ] is None:
                captured[
                    "raw_chunk"
                ] = (
                    result.detach()
                    .cpu()
                    .clone()
                )

            return result

        policy.predict_action_chunk = (
            capture_predict
        )

        call_kwargs = dict(
            kwargs
        )

        call_kwargs[
            "postprocessor"
        ] = capture_pp

        # Use the frozen rollout setup exactly as-is through
        # first-chunk generation. CapturePostprocessor raises
        # InitialChunkCaptured immediately after postprocessing,
        # before the first action is executed in MuJoCo.
        try:
            try:
                original_run_rollout(
                    **call_kwargs
                )
            except InitialChunkCaptured:
                pass
            else:
                raise RuntimeError(
                    "Frozen rollout returned normally before "
                    "the extractor stopped after first chunk."
                )
        finally:
            policy.predict_action_chunk = (
                original_predict
            )

        if captured["noise"] is None:
            raise RuntimeError(
                "No noise tensor was captured."
            )

        if (
            captured[
                "raw_chunk"
            ]
            is None
        ):
            raise RuntimeError(
                "No raw action chunk was captured."
            )

        if (
            capture_pp.processed
            is None
        ):
            raise RuntimeError(
                "No processed action chunk was captured."
            )

        if capture_pp.call_count != 1:
            raise RuntimeError(
                "Expected exactly one postprocessor "
                f"call, got {capture_pp.call_count}"
            )

        processed = (
            capture_pp.processed
            .numpy()
        )

        if processed.shape != (
            1,
            50,
            6,
        ):
            raise RuntimeError(
                "Unexpected processed action "
                f"shape: {processed.shape}"
            )

        processed = (
            processed[0]
            .astype(
                np.float64,
                copy=False,
            )
        )

        if not np.isfinite(
            processed
        ).all():
            raise RuntimeError(
                "Non-finite processed action."
            )

        clipped = np.clip(
            processed,
            ctrl_ranges[:, 0],
            ctrl_ranges[:, 1],
        )

        if not np.isfinite(
            clipped
        ).all():
            raise RuntimeError(
                "Non-finite clipped action."
            )

        # No MuJoCo integration is allowed in this experiment.
        # mj_forward() does not advance data.time, so data.time
        # must still be exactly zero here.
        data_time = float(
            kwargs["data"].time
        )

        if not math.isclose(
            data_time,
            0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                "Physics advanced during initial action "
                f"extraction: data.time={data_time:.12f}"
            )

        # The frozen rollout has already constructed the robot
        # from nominal x=0.240 and moved only the object to the
        # requested x position. Read the robot state directly
        # from that unchanged MuJoCo state.
        joint_names = list(
            kwargs[
                "dataset_config"
            ][
                "state"
            ][
                "mujoco_joints"
            ]
        )

        initial_state = (
            kwargs["gen"]
            .get_state(
                kwargs["model"],
                kwargs["data"],
                joint_names,
            )
            .copy()
            .astype(np.float32)
        )

        initial_state = np.asarray(
            initial_state,
            dtype=np.float64,
        ).reshape(-1)

        if initial_state.shape != (6,):
            raise RuntimeError(
                "Unexpected initial state shape: "
                f"{initial_state.shape}"
            )

        object_x = float(
            kwargs["object_x"]
        )

        object_y = float(
            kwargs["object_y"]
        )

        pos_id = position_id(
            object_x
        )

        variation = kwargs[
            "variation"
        ]

        variation_id = str(
            variation["id"]
        )

        noise_seed = int(
            kwargs["noise_seed"]
        )

        action_names = list(
            kwargs["base"].ACTION_NAMES
        )

        if len(action_names) != 6:
            raise RuntimeError(
                "Expected six action names, got "
                f"{action_names}"
            )

        noise_np = (
            captured["noise"]
            .numpy()
        )

        raw_np = (
            captured["raw_chunk"]
            .numpy()
        )

        noise_hash = sha256_array(
            noise_np
        )

        raw_chunk_hash = sha256_array(
            raw_np
        )

        processed_hash = sha256_array(
            processed
        )

        clipped_hash = sha256_array(
            clipped
        )

        difference = np.abs(
            clipped
            - processed
        )

        clipped_mask = (
            difference > 1e-12
        )

        manifest_row = {
            "model":
                args.model,
            "position_id":
                pos_id,
            "object_x_m":
                object_x,
            "object_y_m":
                object_y,
            "variation_id":
                variation_id,
            "noise_seed":
                noise_seed,
            "noise_sha256":
                noise_hash,
            "raw_chunk_sha256":
                raw_chunk_hash,
            "processed_chunk_sha256":
                processed_hash,
            "clipped_chunk_sha256":
                clipped_hash,
            "clipped_values":
                int(
                    clipped_mask.sum()
                ),
            "max_clip_delta":
                float(
                    difference.max()
                ),
        }

        for index, value in enumerate(
            initial_state
        ):
            manifest_row[
                f"initial_state_{index}"
            ] = float(value)

        manifest_rows.append(
            manifest_row
        )

        for action_step in range(50):
            for action_index in range(6):
                action_rows.append(
                    {
                        "model":
                            args.model,
                        "position_id":
                            pos_id,
                        "object_x_m":
                            object_x,
                        "object_y_m":
                            object_y,
                        "variation_id":
                            variation_id,
                        "noise_seed":
                            noise_seed,
                        "action_step":
                            action_step,
                        "action_index":
                            action_index,
                        "action_name":
                            action_names[
                                action_index
                            ],
                        "postprocessed_action":
                            float(
                                processed[
                                    action_step,
                                    action_index,
                                ]
                            ),
                        "clipped_action":
                            float(
                                clipped[
                                    action_step,
                                    action_index,
                                ]
                            ),
                        "was_clipped":
                            int(
                                clipped_mask[
                                    action_step,
                                    action_index,
                                ]
                            ),
                    }
                )

        # Compatibility return value for the reused
        # frozen screen.main() scaffold.
        #
        # These closed-loop fields are not Action Response
        # measurements and are discarded together with
        # _screen_internal after extraction. No MuJoCo
        # integration step has occurred.
        scaffold_result = {
            "success":
                False,
            "success_frame":
                None,
            "initial_object_z_m":
                float(
                    kwargs["data"].site_xpos[
                        kwargs["object_site_id"],
                        2,
                    ]
                ),
            "final_lift_m":
                0.0,
            "max_lift_m":
                0.0,
            "maximum_hold_frames":
                0,
            "total_clipped_values":
                0,
            "max_clip_delta":
                0.0,
            "chunk_count":
                1,
            "initial_state":
                initial_state.astype(
                    np.float32,
                    copy=True,
                ),
            "clip_count_by_action":
                np.zeros(
                    6,
                    dtype=np.int64,
                ),
            "max_clip_by_action":
                np.zeros(
                    6,
                    dtype=np.float64,
                ),
        }

        return scaffold_result

    screen.run_rollout = (
        patched_run_rollout
    )

    screen_argv = [
        str(screen_path),
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(internal_output),
        "--object-y",
        "0.0",
        "--object-xs",
        *[
            f"{float(x):.12g}"
            for x in args.object_xs
        ],
        "--variation-ids",
        *args.variation_ids,
        "--noise-seeds",
        *[
            str(seed)
            for seed
            in args.noise_seeds
        ],
        "--frames",
        "210",
        "--overwrite",
    ]

    previous_argv = sys.argv

    try:
        sys.argv = screen_argv

        with runtime_log.open(
            "w",
            encoding="utf-8",
        ) as log_file:
            with contextlib.redirect_stdout(
                log_file
            ):
                screen.main()

    finally:
        sys.argv = previous_argv

    expected_conditions = (
        len(args.object_xs)
        * len(args.variation_ids)
        * len(args.noise_seeds)
    )

    if len(
        manifest_rows
    ) != expected_conditions:
        raise RuntimeError(
            "Unexpected condition count: "
            f"{len(manifest_rows)} "
            f"!= {expected_conditions}"
        )

    expected_action_rows = (
        expected_conditions
        * 50
        * 6
    )

    if len(
        action_rows
    ) != expected_action_rows:
        raise RuntimeError(
            "Unexpected action row count: "
            f"{len(action_rows)} "
            f"!= {expected_action_rows}"
        )

    condition_keys = [
        (
            row["position_id"],
            row["variation_id"],
            row["noise_seed"],
        )
        for row
        in manifest_rows
    ]

    if len(
        set(condition_keys)
    ) != expected_conditions:
        raise RuntimeError(
            "Duplicate condition key detected."
        )

    # For one seed, Local XY resets the torch generator
    # at every rollout. Therefore the first noise tensor
    # must be identical across positions and variations
    # within a model.
    for seed in args.noise_seeds:
        hashes = {
            row[
                "noise_sha256"
            ]
            for row
            in manifest_rows
            if int(
                row["noise_seed"]
            ) == int(seed)
        }

        if len(hashes) != 1:
            raise RuntimeError(
                f"Seed {seed} produced "
                f"{len(hashes)} first-noise tensors."
            )

    # Initial robot state must be identical across
    # x positions for the same variation / seed.
    for variation_id in args.variation_ids:
        for seed in args.noise_seeds:
            rows = [
                row
                for row
                in manifest_rows
                if (
                    row[
                        "variation_id"
                    ]
                    == variation_id
                    and int(
                        row[
                            "noise_seed"
                        ]
                    )
                    == int(seed)
                )
            ]

            if len(rows) != len(
                args.object_xs
            ):
                raise RuntimeError(
                    "Missing position in state check."
                )

            reference = np.asarray(
                [
                    rows[0][
                        f"initial_state_{i}"
                    ]
                    for i in range(6)
                ],
                dtype=np.float64,
            )

            for row in rows[1:]:
                candidate = np.asarray(
                    [
                        row[
                            f"initial_state_{i}"
                        ]
                        for i in range(6)
                    ],
                    dtype=np.float64,
                )

                difference = float(
                    np.max(
                        np.abs(
                            candidate
                            - reference
                        )
                    )
                )

                if difference > 1e-12:
                    raise RuntimeError(
                        "Initial robot state changed "
                        "across x positions: "
                        f"{variation_id=} "
                        f"{seed=} "
                        f"{difference=:.3e}"
                    )

    raw_fields = [
        "model",
        "position_id",
        "object_x_m",
        "object_y_m",
        "variation_id",
        "noise_seed",
        "action_step",
        "action_index",
        "action_name",
        "postprocessed_action",
        "clipped_action",
        "was_clipped",
    ]

    with raw_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=raw_fields,
        )
        writer.writeheader()
        writer.writerows(
            action_rows
        )

    manifest_fields = [
        "model",
        "position_id",
        "object_x_m",
        "object_y_m",
        "variation_id",
        "noise_seed",
        *[
            f"initial_state_{i}"
            for i in range(6)
        ],
        "noise_sha256",
        "raw_chunk_sha256",
        "processed_chunk_sha256",
        "clipped_chunk_sha256",
        "clipped_values",
        "max_clip_delta",
    ]

    with manifest_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=manifest_fields,
        )
        writer.writeheader()
        writer.writerows(
            manifest_rows
        )

    metadata = {
        "experiment":
            "x_axis_action_response_v1",
        "model":
            args.model,
        "checkpoint":
            str(checkpoint),
        "screen_source":
            str(
                screen_path.relative_to(
                    ROOT
                )
            ),
        "screen_source_sha256":
            sha256_file(
                screen_path
            ),
        "object_x_m":
            [
                float(x)
                for x
                in args.object_xs
            ],
        "object_y_m":
            0.0,
        "variation_ids":
            list(
                args.variation_ids
            ),
        "noise_seeds":
            [
                int(seed)
                for seed
                in args.noise_seeds
            ],
        "action_chunk_steps":
            50,
        "action_dimensions":
            6,
        "conditions":
            expected_conditions,
        "raw_action_rows":
            expected_action_rows,
        "frozen_rollout_frames_argument":
            210,
        "physics_steps_executed":
            0,
        "analysis_semantics":
            (
                "Only the initial policy action chunk is "
                "retained. The extractor exits immediately "
                "after first-chunk postprocessing and before "
                "any MuJoCo integration step."
            ),
        "primary_action":
            "postprocessed physical action",
        "secondary_action":
            "MuJoCo ctrlrange clipped action",
        "first_noise_reset_per_condition":
            True,
        "initial_state_nominal_x_m":
            0.240,
    }

    metadata_json.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # The original screen output is only a scaffold used
    # to guarantee identical setup. It contains meaningless
    # one-frame success summaries, so remove it.
    if internal_output.exists():
        shutil.rmtree(
            internal_output
        )

    print(
        "model:",
        args.model,
    )
    print(
        "conditions:",
        expected_conditions,
    )
    print(
        "action rows:",
        expected_action_rows,
    )
    print(
        "manifest:",
        manifest_csv,
    )
    print(
        "raw actions:",
        raw_csv,
    )
    print(
        "metadata:",
        metadata_json,
    )
    print(
        "runtime log:",
        runtime_log,
    )
    print(
        "X ACTION RESPONSE EXTRACTION PASSED"
    )


if __name__ == "__main__":
    main()
