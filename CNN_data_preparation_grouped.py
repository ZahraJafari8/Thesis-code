# -*- coding: utf-8 -*-

"""Model data preparation with optional engine IDs for grouped validation."""

import json
import random as rd

import numpy as np
import pandas as pd


# Retrieve settings used by the original data-preparation pipeline.
with open("settings.json", "r") as settings_file:
    settings = json.load(settings_file)

train_model = settings["training"]
test_model = settings["testing"]
r_early = settings["r_early"]
input_names = settings["input_parameter_names"]


def input_format_prep(
    instance,
    window_size,
    skipped_sensors,
    return_engine_ids=False,
):
    """Prepare samples and RUL targets.

    When preparing training data, ``return_engine_ids=True`` returns a third
    array containing the engine ID associated with every window. The IDs are
    shuffled together with the corresponding samples and targets.
    """
    if train_model:
        return prepare_training_data(
            instance,
            window_size,
            skipped_sensors,
            return_engine_ids=return_engine_ids,
        )

    if test_model:
        if return_engine_ids:
            raise ValueError(
                "Engine IDs can only be requested while preparing training data."
            )
        return prepare_testing_data(instance, window_size, skipped_sensors)

    raise ValueError(
        "Exactly one of settings['training'] and settings['testing'] must be True."
    )


def prepare_training_data(
    instance,
    window_size,
    skipped_sensors,
    return_engine_ids=False,
):
    """Read and prepare normalized training data for one C-MAPSS subset."""
    input_targets = pd.read_csv(
        f"./data/input/nooc_TRAIN_{instance}_Input.txt",
        sep=" ",
        header=None,
    )

    return prepare_training_data_model(
        instance,
        window_size,
        skipped_sensors,
        input_targets,
        return_engine_ids=return_engine_ids,
    )


def prepare_testing_data(instance, window_size, skipped_sensors):
    """Read and prepare normalized testing data for one C-MAPSS subset."""
    input_targets = pd.read_csv(
        f"./data/input/nooc_TEST_{instance}_Input.txt",
        sep=" ",
        header=None,
    )

    return prepare_testing_data_model(
        instance,
        window_size,
        skipped_sensors,
        input_targets,
    )


def prepare_training_data_model(
    instance,
    window_size,
    skipped_sensors,
    input_targets,
    return_engine_ids=False,
):
    """Create rolling training windows and optionally retain engine IDs."""
    seed = 19
    min_size = window_size

    input_targets.columns = input_names
    input_targets = input_targets.drop(columns=skipped_sensors)
    input_targets = input_targets.drop(columns=["Current opcon"])

    all_ids = np.unique(input_targets["ID"])

    target_ruls = []
    test_samples = []
    engine_ids = []

    for engine_number in all_ids:
        row_numbers = list(
            input_targets[input_targets["ID"] == engine_number].index
        )
        if not row_numbers:
            continue

        last_index = row_numbers[-1]
        first_index = row_numbers[0]
        rownumber = first_index - (window_size - min_size)

        while (rownumber + window_size) <= (last_index + 1):
            input_list = []
            current_row = rownumber + window_size

            target_rul = min(
                input_targets["RUL"].iloc[current_row - 1],
                r_early,
            )
            target_ruls.append(target_rul)

            if rownumber < first_index:
                length_missing = first_index - rownumber
                zeroes = [0] * length_missing

                for column in input_targets.columns:
                    if column in {"ID", "RUL"}:
                        continue

                    input_column = list(
                        input_targets[column].iloc[first_index:current_row]
                    )
                    input_column = zeroes + input_column
                    input_list.append(input_column)
            else:
                for column in input_targets.columns:
                    if column in {"ID", "RUL"}:
                        continue

                    input_column = list(
                        input_targets[column].iloc[rownumber:current_row]
                    )
                    input_list.append(input_column)

            test_samples.append(input_list)
            engine_ids.append(engine_number)
            rownumber += 1

    test_samples = np.asarray(test_samples)
    target_ruls = np.asarray(target_ruls)
    engine_ids = np.asarray(engine_ids)

    if len(test_samples) == 0:
        raise ValueError(
            f"No training windows were created for subset {instance}."
        )

    # Shuffle samples, targets, and engine IDs together, preserving alignment.
    order = list(range(len(test_samples)))
    rd.seed(seed)
    rd.shuffle(order)

    test_samples = test_samples[order]
    target_ruls = target_ruls[order]
    engine_ids = engine_ids[order]

    if return_engine_ids:
        return test_samples, target_ruls, engine_ids

    # Preserve the original two-return-value interface for older scripts.
    return test_samples, target_ruls


def prepare_testing_data_model(
    instance,
    window_size,
    skipped_sensors,
    input_targets,
):
    """Prepare the last observed window for each test engine."""
    del instance  # Kept in the signature for compatibility with the original code.

    input_targets.columns = input_names
    input_targets = input_targets.drop(columns=skipped_sensors)
    input_targets = input_targets.drop(columns=["Current opcon"])

    all_ids = np.unique(input_targets["ID"])

    target_ruls = []
    test_samples = []

    for engine_number in all_ids:
        engine_data = input_targets[
            input_targets["ID"] == engine_number
        ]

        sensor_columns = [
            column
            for column in engine_data.columns
            if column not in {"ID", "RUL"}
        ]

        sensor_data = engine_data[sensor_columns].to_numpy(dtype=np.float32)
        sensor_data = sensor_data[-window_size:]

        if len(sensor_data) < window_size:
            missing = window_size - len(sensor_data)
            zeroes = np.zeros(
                (missing, len(sensor_columns)),
                dtype=np.float32,
            )
            sensor_data = np.vstack([zeroes, sensor_data])

        # Match the original model input convention: (sensors, time).
        sample = sensor_data.T

        target_rul = min(engine_data["RUL"].iloc[-1], r_early)
        test_samples.append(sample)
        target_ruls.append(target_rul)

    return (
        np.asarray(test_samples, dtype=np.float32),
        np.asarray(target_ruls, dtype=np.float32),
    )
