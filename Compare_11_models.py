
import os
import json
import random
import gc
import csv

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

# Import the model module.
# If your file is named CNN_model_attention_revised.py,
# replace the import below with that filename.
import CNN_model as model_module


# ============================================================
# 1. Comparison configuration
# ============================================================

N_MC_PASSES = 50
MC_SEED = 7042018

WEIGHTS_DIR = Path("./weights")
RESULTS_DIR = Path("./results")
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

settings = model_module.settings

dataset_numbers = settings["c-mapss_subfolders"]

if len(dataset_numbers) != 1:
    raise ValueError(
        "Select exactly one dataset in settings.json."
    )

subset = f"FD00{dataset_numbers[0]}"

dropout_rate = float(settings["dropout_rate"])
window_size = int(settings["window_size"])
batch_size = int(settings["batch_size"])

sensors_to_use = settings["sensors_to_use"]
sensor_count = len(sensors_to_use)

num_heads = int(settings.get("attn_num_heads", 1))
key_dim = int(settings.get("attn_key_dim", 10))
attn_dropout = float(settings.get("attn_dropout", 0.0))

validation_fraction = float(
    settings.get("validation_fraction", 0.2)
)

experiment_seed = int(
    settings.get("experiment_seed", 42)
)


# ============================================================
# 2. Define all 11 experiment configurations
# ============================================================

MODEL_SPECS = [
    ("baseline", "Baseline CNN", None),

    ("sensor_attn", "Sensor Attention", None),
    ("temporal_attn", "Temporal Attention", None),
    ("dual_attn", "Dual Attention", None),

    ("sensor_gating", "Sensor Gating", None),
    ("temporal_gating", "Temporal Gating", None),
    ("dual_gating", "Dual Gating", None),

    ("dynamic_gating", "Dynamic Gating (1,1)", (1, 1)),
    ("dynamic_gating", "Dynamic Gating (1,3)", (1, 3)),
    ("dynamic_gating", "Dynamic Gating (1,5)", (1, 5)),
    ("dynamic_gating", "Dynamic Gating (3,3)", (3, 3)),
]


def value_tag(value):
    return str(value).replace("-", "m").replace(".", "p")


def make_experiment_stem(mode, kernel=None):

    stem = (
        f"{subset}_sim_mc_dropout_{mode}"
        f"_h{num_heads}_k{key_dim}"
        f"_ad{value_tag(attn_dropout)}"
        f"_dr{value_tag(dropout_rate)}"
        f"_w{window_size}_s{sensor_count}"
    )

    if mode == "dynamic_gating":
        if kernel is None:
            raise ValueError(
                "Dynamic Gating requires a kernel size."
            )

        stem += f"_dgk{kernel[0]}x{kernel[1]}"

    return stem


# ============================================================
# 3. Prepare the exact same validation dataset
# ============================================================

print("\nPreparing FD001 validation dataset...")

all_sensors = settings["all_sensors"]

skipped_sensors = [
    sensor for sensor in all_sensors
    if sensor not in sensors_to_use
]

prepared_data = model_module.input_format_prep(
    subset,
    window_size,
    skipped_sensors,
    return_engine_ids=True
)

raw_samples, raw_targets, engine_ids = prepared_data

raw_samples = np.asarray(raw_samples, dtype=np.float32)
raw_targets = np.asarray(raw_targets, dtype=np.float32)
engine_ids = np.asarray(engine_ids)

samples = np.expand_dims(raw_samples, axis=-1)

expected_shape = (sensor_count, window_size, 1)

if samples.shape[1:] != expected_shape:
    raise ValueError(
        f"Unexpected input shape: {samples.shape}. "
        f"Expected (samples, {expected_shape})."
    )

(
    x_train,
    y_train,
    x_val,
    y_val,
    train_engine_ids,
    val_engine_ids
) = model_module.split_by_engine(
    samples,
    raw_targets,
    engine_ids,
    val_fraction=validation_fraction,
    seed=experiment_seed
)

y_val = np.asarray(y_val).reshape(-1)

print("Dataset:", subset)
print("Validation shape:", x_val.shape)
print("Validation targets:", y_val.shape)
print("Validation engines:", len(val_engine_ids))
print("Engine overlap:", np.intersect1d(
    train_engine_ids, val_engine_ids
).tolist())


# ============================================================
# 4. Check checkpoint and metadata files
# ============================================================

experiments = []

for mode, label, kernel in MODEL_SPECS:

    stem = make_experiment_stem(mode, kernel)

    checkpoint_path = WEIGHTS_DIR / f"{stem}_best.keras"
    meta_path = WEIGHTS_DIR / f"{stem}_meta.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing model checkpoint:\n{checkpoint_path}"
        )

    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing metadata file:\n{meta_path}"
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    config = meta.get("experiment_config", {})

    if config.get("attention_mode") != mode:
        raise ValueError(
            f"Attention mode mismatch for {label}."
        )

    saved_val_engines = config.get("validation_engine_ids")

    if saved_val_engines is None:
        raise ValueError(
            f"Validation engine IDs missing in {meta_path}."
        )

    if set(map(int, saved_val_engines)) != set(
        map(int, val_engine_ids)
    ):
        raise ValueError(
            f"Validation split mismatch for {label}. "
            "Cannot make a fair comparison."
        )

    saved_train_engines = config.get("training_engine_ids")

    if saved_train_engines is not None:
        if set(map(int, saved_train_engines)) & set(
            map(int, saved_val_engines)
        ):
            raise ValueError(
                f"Engine leakage detected in {label} metadata."
            )

    if mode == "dynamic_gating":
        saved_kernel = config.get("dynamic_gate_kernel")

        if saved_kernel is not None:
            if tuple(saved_kernel) != tuple(kernel):
                raise ValueError(
                    f"Kernel mismatch for {label}."
                )

    experiments.append({
        "mode": mode,
        "label": label,
        "kernel": kernel,
        "stem": stem,
        "checkpoint": checkpoint_path,
        "meta": meta,
        "best_val_mse_recorded": float(
            meta["best_val_loss"]
        ),
        "best_epoch": int(meta["best_epoch"])
    })

print(f"\nVerified {len(experiments)} saved experiments.")
print("All models use the same validation engines.")


# ============================================================
# 5. Define custom objects for model loading
# ============================================================

custom_objects = {
    "MCDropout": model_module.MCDropout,
    "SensorGating": model_module.SensorGating,
    "TemporalGating": model_module.TemporalGating,
    "DynamicSensorTimeGating":
        model_module.DynamicSensorTimeGating,
}


# ============================================================
# 6. Compute probabilistic evaluation metrics
# ============================================================

def calculate_interval_metrics(predictions, true_values, alpha):

    """
    Uses the same percentile-index convention as the
    existing test evaluation implementation.
    """

    number_of_runs = predictions.shape[0]

    sorted_predictions = np.sort(predictions, axis=0)

    percentile_lower = 0.5 - 0.5 * alpha
    percentile_higher = 0.5 + 0.5 * alpha

    lower_index = max(
        0,
        int(percentile_lower * number_of_runs) - 1
    )

    upper_index = min(
        number_of_runs - 1,
        int(percentile_higher * number_of_runs) - 1
    )

    lower_bounds = sorted_predictions[lower_index]
    upper_bounds = sorted_predictions[upper_index]

    coverage = np.mean(
        (lower_bounds <= true_values) &
        (true_values <= upper_bounds)
    )

    mean_width = np.mean(
        upper_bounds - lower_bounds
    )

    return float(coverage), float(mean_width)


def evaluate_model(experiment):

    label = experiment["label"]
    checkpoint_path = experiment["checkpoint"]

    print("\n" + "=" * 70)
    print("Evaluating:", label)
    print("=" * 70)

    # Reset seeds for a repeatable comparison procedure.
    random.seed(MC_SEED)
    np.random.seed(MC_SEED)
    tf.random.set_seed(MC_SEED)

    tf.keras.backend.clear_session()

    model = tf.keras.models.load_model(
        checkpoint_path,
        custom_objects=custom_objects,
        compile=False
    )

    print("Parameters:", model.count_params())
    print("MC passes:", N_MC_PASSES)

    mc_predictions = []

    for run in range(N_MC_PASSES):

        prediction = model.predict(
            x_val,
            batch_size=batch_size,
            verbose=0
        ).reshape(-1)

        # Match the rounding convention used in test evaluation.
        prediction = np.rint(prediction)

        mc_predictions.append(prediction)

        if (run + 1) % 10 == 0:
            print(
                f"Completed MC passes: "
                f"{run + 1}/{N_MC_PASSES}"
            )

    # Shape: (MC passes, validation samples)
    mc_predictions = np.asarray(
        mc_predictions,
        dtype=np.float32
    )

    # Average Monte Carlo prediction for each validation sample.
    mean_predictions = np.mean(
        mc_predictions,
        axis=0
    )

    errors = mean_predictions - y_val

    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))

    # Predictive uncertainty.
    mean_variance = float(
        np.mean(np.var(mc_predictions, axis=0))
    )

    mean_std = float(
        np.mean(np.std(mc_predictions, axis=0))
    )

    # Prediction interval coverage and width.
    cov_50, width_50 = calculate_interval_metrics(
        mc_predictions, y_val, 0.50
    )

    cov_90, width_90 = calculate_interval_metrics(
        mc_predictions, y_val, 0.90
    )

    cov_95, width_95 = calculate_interval_metrics(
        mc_predictions, y_val, 0.95
    )

    result = {
        "model": label,
        "mode": experiment["mode"],
        "kernel": (
            str(experiment["kernel"])
            if experiment["kernel"] is not None
            else ""
        ),

        "best_epoch": experiment["best_epoch"],

        # Metric recorded during original training.
        "recorded_best_val_mse":
            experiment["best_val_mse_recorded"],

        # Metrics recomputed from the saved checkpoint.
        "mc_mean_val_mse": mse,
        "mc_mean_val_rmse": rmse,
        "mc_mean_val_mae": mae,

        "coverage_50": cov_50,
        "width_50": width_50,

        "coverage_90": cov_90,
        "width_90": width_90,

        "coverage_95": cov_95,
        "width_95": width_95,

        "mean_variance": mean_variance,
        "mean_std": mean_std,

        "parameters": model.count_params()
    }

    print(f"Recorded best val MSE: {result['recorded_best_val_mse']:.4f}")
    print(f"Re-evaluated MC-mean MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"Coverage 50%: {cov_50:.3f}")
    print(f"Coverage 90%: {cov_90:.3f}")
    print(f"Coverage 95%: {cov_95:.3f}")

    del model
    del mc_predictions
    tf.keras.backend.clear_session()
    gc.collect()

    return result


# ============================================================
# 7. Evaluate all 11 saved models
# ============================================================

all_results = []

for experiment in experiments:

    result = evaluate_model(experiment)
    all_results.append(result)


# ============================================================
# 8. Sort results by re-evaluated validation MSE
# ============================================================

all_results.sort(
    key=lambda item: item["mc_mean_val_mse"]
)

print("\n\n" + "=" * 110)
print("FINAL COMPARISON - FD001 VALIDATION")
print("=" * 110)

print(
    f"{'Model':27s}"
    f"{'MSE':>12s}"
    f"{'RMSE':>12s}"
    f"{'MAE':>12s}"
    f"{'Best Epoch':>12s}"
)

for r in all_results:

    print(
        f"{r['model']:27s}"
        f"{r['mc_mean_val_mse']:12.3f}"
        f"{r['mc_mean_val_rmse']:12.3f}"
        f"{r['mc_mean_val_mae']:12.3f}"
        f"{r['best_epoch']:12d}"
    )


# ============================================================
# 9. Save results to CSV
# ============================================================

csv_path = RESULTS_DIR / "comparison_11_models_validation.csv"

fieldnames = list(all_results[0].keys())

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)


# ============================================================
# 10. Plot validation MSE comparison
# ============================================================

names = [r["model"] for r in all_results]
mse_values = [r["mc_mean_val_mse"] for r in all_results]

fig, ax = plt.subplots(figsize=(13, 8))

bars = ax.barh(names, mse_values)

ax.invert_yaxis()

for bar, value in zip(bars, mse_values):

    ax.text(
        value + 1,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f}",
        va="center",
        fontsize=9
    )

ax.set_title(
    "11 Saved Models - Validation MSE Comparison",
    fontsize=14
)

ax.set_xlabel("MSE (Lower is Better)")
ax.set_ylabel("Model")

ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

ax.set_xlim(0, max(mse_values) * 1.15)

plt.tight_layout()

mse_figure = FIGURES_DIR / "11_models_validation_mse.png"

plt.savefig(
    mse_figure,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 11. Plot RMSE and MAE comparison
# ============================================================

positions = np.arange(len(all_results))
bar_width = 0.38

rmse_values = [
    r["mc_mean_val_rmse"] for r in all_results
]

mae_values = [
    r["mc_mean_val_mae"] for r in all_results
]

fig, ax = plt.subplots(figsize=(14, 8))

ax.barh(
    positions - bar_width / 2,
    rmse_values,
    bar_width,
    label="RMSE"
)

ax.barh(
    positions + bar_width / 2,
    mae_values,
    bar_width,
    label="MAE"
)

ax.set_yticks(positions)
ax.set_yticklabels(names)

ax.invert_yaxis()

ax.set_title(
    "11 Saved Models - Validation RMSE and MAE",
    fontsize=14
)

ax.set_xlabel("Error in RUL cycles (Lower is Better)")
ax.legend()

ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

plt.tight_layout()

error_figure = FIGURES_DIR / "11_models_validation_rmse_mae.png"

plt.savefig(
    error_figure,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 12. Finish
# ============================================================

print("\n" + "=" * 70)
print("COMPARISON FINISHED")
print("=" * 70)

print("CSV:", csv_path)
print("MSE figure:", mse_figure)
print("RMSE / MAE figure:", error_figure)

print("\nBest model by re-evaluated validation MSE:")
print(all_results[0]["model"])

print(
    "Re-evaluated MSE:",
    round(all_results[0]["mc_mean_val_mse"], 4)
)
