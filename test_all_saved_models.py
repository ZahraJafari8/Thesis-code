# -*- coding: utf-8 -*-
"""
Run the FD001 test set with every saved best-validation checkpoint.

This script discovers weights/FD001_sim_mc_dropout_*_best.keras,
loads each model, and saves separately tagged MC prediction files.
It does not train models or overwrite their checkpoints.
"""

import os
import glob
import gc
import pickle
import json
import numpy as np
import tensorflow as tf

import CNN_model as model_module
from metrics_RUL_predictions_tagged import test_montecarlo_output


DATA_SUBSET = "FD001"
WEIGHTS_DIR = os.path.join(".", "weights")

# Set True to recompute outputs even when complete outputs already exist.
FORCE_RETEST = False

# Set for each checkpoint during the loop; used to avoid reusing stale outputs.
CURRENT_CHECKPOINT_PATH = None


CUSTOM_OBJECTS = {
    "MCDropout": model_module.MCDropout,
    "SensorGating": model_module.SensorGating,
    "TemporalGating": model_module.TemporalGating,
    "DynamicSensorTimeGating": model_module.DynamicSensorTimeGating,
}


def output_paths(model_name):
    """Return the three tagged prediction-output paths for one checkpoint."""
    model_tag = model_name.replace(f"{DATA_SUBSET}_", "", 1)
    result_stem = f"{DATA_SUBSET}_{model_tag}"
    data_dir = os.path.join(".", "data", DATA_SUBSET)
    return {
        "true": os.path.join(data_dir, f"{result_stem}_test_engine_true_RUL"),
        "mean": os.path.join(data_dir, f"{result_stem}_test_engine_mean_prediction"),
        "samples": os.path.join(data_dir, f"{result_stem}_test_engine_all_predictions"),
    }


def outputs_are_complete(paths, expected_runs):
    """Skip a model only when all tagged files exist and contain expected MC runs."""
    if not all(os.path.isfile(path) for path in paths.values()):
        return False

    try:
        with open(paths["true"], "rb") as f:
            true_rul = pickle.load(f)
        with open(paths["mean"], "rb") as f:
            mean_rul = pickle.load(f)
        with open(paths["samples"], "rb") as f:
            samples = pickle.load(f)

        if not (set(true_rul) == set(mean_rul) == set(samples)):
            return False
        if not samples:
            return False

        # Do not reuse outputs created before a newer checkpoint.
        checkpoint_mtime = os.path.getmtime(CURRENT_CHECKPOINT_PATH)
        if any(os.path.getmtime(path) < checkpoint_mtime for path in paths.values()):
            return False

        run_counts = [
            len(np.asarray(values).reshape(-1))
            for values in samples.values()
        ]
        return all(count == expected_runs for count in run_counts)
    except Exception:
        return False



def validate_checkpoint_metadata(checkpoint_path, current_sensors, current_window):
    """Check that the checkpoint was trained with the same input definition."""
    metadata_path = checkpoint_path[:-len("_best.keras")] + "_meta.json"

    if not os.path.isfile(metadata_path):
        print(
            "WARNING: metadata file is missing; validating only the input tensor shape."
        )
        return

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    saved_config = metadata.get("experiment_config", {})
    saved_sensors = saved_config.get("sensors_to_use")
    saved_window = saved_config.get("window_size")

    if saved_sensors is not None and list(saved_sensors) != list(current_sensors):
        raise ValueError(
            "Checkpoint sensor list does not match the current test-data "
            f"preparation. Saved={saved_sensors}, current={list(current_sensors)}"
        )

    if saved_window is not None and int(saved_window) != int(current_window):
        raise ValueError(
            "Checkpoint window_size does not match the current test-data "
            f"preparation. Saved={saved_window}, current={current_window}"
        )


def prepare_test_data():
    """Prepare FD001 test inputs once using the settings shared by all models."""
    settings = model_module.settings
    all_sensors = settings["all_sensors"]
    sensors_to_use = model_module.sensors_to_use
    skipped_sensors = [s for s in all_sensors if s not in sensors_to_use]
    window_size = int(model_module.window_size)

    prepared = model_module.input_format_prep(
        DATA_SUBSET,
        window_size,
        skipped_sensors,
        return_engine_ids=False,
    )

    test_samples = np.asarray(prepared[0], dtype=np.float32)
    target_ruls = np.asarray(prepared[1], dtype=np.float32)
    test_samples = np.expand_dims(test_samples, axis=-1)

    expected_shape = (len(sensors_to_use), window_size, 1)
    if test_samples.ndim != 4 or test_samples.shape[1:] != expected_shape:
        raise ValueError(
            f"Unexpected test input shape {test_samples.shape}; "
            f"expected (samples, {expected_shape})."
        )

    if len(test_samples) != len(target_ruls):
        raise ValueError(
            f"Test sample count ({len(test_samples)}) does not match "
            f"target count ({len(target_ruls)})."
        )

    return test_samples, target_ruls


def main():
    if not os.path.isdir(WEIGHTS_DIR):
        raise FileNotFoundError(
            f"Weights directory not found: {WEIGHTS_DIR}"
        )

    checkpoint_pattern = os.path.join(
        WEIGHTS_DIR,
        f"{DATA_SUBSET}_sim_mc_dropout_*_best.keras",
    )
    checkpoints = sorted(glob.glob(checkpoint_pattern))

    if not checkpoints:
        raise FileNotFoundError(
            f"No best checkpoints found using pattern:\n{checkpoint_pattern}"
        )

    test_runs = int(model_module.settings.get("no_test_runs", 1000))
    if test_runs < 1:
        raise ValueError("no_test_runs must be a positive integer.")

    flight_cycles = model_module.settings.get("plot_rul_flight_cycles", [])

    print("=" * 90)
    print(f"Testing all saved checkpoints for {DATA_SUBSET}")
    print(f"Found checkpoints: {len(checkpoints)}")
    print(f"MC passes per engine: {test_runs}")
    print("=" * 90)

    test_samples, target_ruls = prepare_test_data()
    print(f"Test input shape: {test_samples.shape}")
    print(f"Number of test targets: {len(target_ruls)}")

    successful = []
    skipped = []
    failed = []

    for index, checkpoint_path in enumerate(checkpoints, start=1):
        filename = os.path.basename(checkpoint_path)
        model_name = filename[:-len("_best.keras")]
        model_tag = model_name.replace(f"{DATA_SUBSET}_", "", 1)
        paths = output_paths(model_name)
        global CURRENT_CHECKPOINT_PATH
        CURRENT_CHECKPOINT_PATH = checkpoint_path

        print("\n" + "=" * 90)
        print(f"[{index}/{len(checkpoints)}] {model_name}")
        print("=" * 90)

        if not FORCE_RETEST and outputs_are_complete(paths, test_runs):
            print(
                f"Complete tagged outputs already exist "
                f"({test_runs} MC passes). Skipping."
            )
            skipped.append(model_name)
            continue

        try:
            tf.keras.backend.clear_session()
            gc.collect()

            validate_checkpoint_metadata(
                checkpoint_path,
                current_sensors=model_module.sensors_to_use,
                current_window=model_module.window_size,
            )

            model = tf.keras.models.load_model(
                checkpoint_path,
                custom_objects=CUSTOM_OBJECTS,
                compile=False,
            )

            if tuple(model.input_shape[1:]) != tuple(test_samples.shape[1:]):
                raise ValueError(
                    f"Checkpoint input shape {model.input_shape} does not match "
                    f"prepared test shape {test_samples.shape}."
                )

            print(f"Loaded checkpoint: {checkpoint_path}")
            print(f"Model parameters: {model.count_params()}")
            print(f"Output tag: {model_tag}")

            test_montecarlo_output(
                model=model,
                test_samples=test_samples,
                target_ruls=target_ruls,
                number_of_runs=test_runs,
                flight_cycles=flight_cycles,
                name=DATA_SUBSET,
                output_tag=model_tag,
            )

            successful.append(model_name)

            del model
            tf.keras.backend.clear_session()
            gc.collect()

        except Exception as exc:
            failed.append((model_name, repr(exc)))
            print(f"ERROR while testing {model_name}: {exc}")
            try:
                del model
            except UnboundLocalError:
                pass
            tf.keras.backend.clear_session()
            gc.collect()

    print("\n" + "=" * 90)
    print("BATCH TESTING SUMMARY")
    print("=" * 90)
    print(f"Successful: {len(successful)}")
    for name in successful:
        print(f"  OK      {name}")

    print(f"Skipped (existing complete outputs): {len(skipped)}")
    for name in skipped:
        print(f"  SKIPPED {name}")

    print(f"Failed: {len(failed)}")
    for name, error in failed:
        print(f"  FAILED  {name}: {error}")

    if failed:
        print(
            "\nSome models could not be tested. The error messages above "
            "identify the affected checkpoints."
        )


if __name__ == "__main__":
    main()
