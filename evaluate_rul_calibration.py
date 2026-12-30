"""
Evaluate point accuracy and probabilistic calibration for every model
with tagged MC test outputs in data/FD001.

This script reads MC prediction pickle files; it does not load .keras weights.
Use test_all_saved_models.py first to generate predictions from all checkpoints.
"""

import os
import glob
import pickle
import csv
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_SUBSET = "FD001"
DATA_DIR = os.path.join(".", "data", DATA_SUBSET)
OUTPUT_DIR = os.path.join(".", "data", "PDF")
FIGURE_DIR = os.path.join(".", "figures", "calibration")

ALPHAS = (0.50, 0.90, 0.95)
CURVE_POINTS = 101

SUFFIX_TRUE = "_test_engine_true_RUL"
SUFFIX_MEAN = "_test_engine_mean_prediction"
SUFFIX_SAMPLES = "_test_engine_all_predictions"


def load_pickle(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing input file:\n{path}")
    with open(path, "rb") as file:
        return pickle.load(file)


def discover_model_runs():
    """Find model tags for which all three MC output files are available."""
    pattern = os.path.join(DATA_DIR, f"{DATA_SUBSET}_*{SUFFIX_SAMPLES}")
    sample_files = sorted(glob.glob(pattern))

    runs = []
    incomplete = []

    for sample_path in sample_files:
        file_stem = os.path.basename(sample_path)[:-len(SUFFIX_SAMPLES)]
        prefix = f"{DATA_SUBSET}_"

        if not file_stem.startswith(prefix):
            continue

        model_tag = file_stem[len(prefix):]
        true_path = os.path.join(DATA_DIR, file_stem + SUFFIX_TRUE)
        mean_path = os.path.join(DATA_DIR, file_stem + SUFFIX_MEAN)

        if os.path.isfile(true_path) and os.path.isfile(mean_path):
            runs.append({
                "model_tag": model_tag,
                "file_stem": file_stem,
                "true": true_path,
                "mean": mean_path,
                "samples": sample_path,
            })
        else:
            incomplete.append(model_tag)

    if incomplete:
        print("Ignoring incomplete prediction outputs:")
        for tag in incomplete:
            print(f"  - {tag}")

    return runs


def central_interval(samples, alpha):
    """Return an equal-tailed central interval using the repository's index rule."""
    values = np.sort(np.asarray(samples, dtype=float).reshape(-1))
    if values.size == 0:
        raise ValueError("An engine has an empty Monte Carlo prediction sample.")

    p_low = 0.5 - 0.5 * alpha
    p_high = 0.5 + 0.5 * alpha

    i_low = max(0, int(p_low * values.size) - 1)
    i_high = int(p_high * values.size) - 1
    i_high = min(max(i_high, 0), values.size - 1)

    return float(values[i_low]), float(values[i_high])


def validate_data(true_rul, mean_rul, mc_samples, model_tag):
    if not (set(true_rul) == set(mean_rul) == set(mc_samples)):
        raise ValueError(
            f"Engine IDs do not match across the three files for {model_tag}."
        )
    if not true_rul:
        raise ValueError(f"No test engines found for {model_tag}.")


def evaluate_model(run):
    model_tag = run["model_tag"]
    print("\n" + "=" * 90)
    print(f"Evaluating: {model_tag}")
    print("=" * 90)

    true_rul = load_pickle(run["true"])
    mean_rul = load_pickle(run["mean"])
    mc_samples = load_pickle(run["samples"])

    validate_data(true_rul, mean_rul, mc_samples, model_tag)

    engine_ids = list(true_rul.keys())
    y_true = np.asarray([float(true_rul[e]) for e in engine_ids], dtype=float)
    y_pred = np.asarray([float(mean_rul[e]) for e in engine_ids], dtype=float)

    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError(f"Non-finite true or mean RUL values found for {model_tag}.")

    errors = y_pred - y_true
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    bias = float(np.mean(errors))

    run_counts = [
        len(np.asarray(mc_samples[e]).reshape(-1))
        for e in engine_ids
    ]
    if any(count == 0 for count in run_counts):
        raise ValueError(f"At least one engine has no MC samples for {model_tag}.")

    print(f"Number of test engines: {len(engine_ids)}")
    print(f"MC runs per engine: min={min(run_counts)}, max={max(run_counts)}")
    print(f"RMSE: {rmse:.4f} cycles")
    print(f"MAE : {mae:.4f} cycles")
    print(f"Bias: {bias:.4f} cycles")

    rows = []
    metric_summary = {
        "model_tag": model_tag,
        "number_of_engines": len(engine_ids),
        "mc_runs_min": min(run_counts),
        "mc_runs_max": max(run_counts),
        "RMSE": rmse,
        "MAE": mae,
        "Bias": bias,
        "mean_mc_std": float(np.mean([
            np.std(np.asarray(mc_samples[e], dtype=float))
            for e in engine_ids
        ])),
    }

    for alpha in ALPHAS:
        covered = 0
        widths = []

        for engine in engine_ids:
            lower, upper = central_interval(mc_samples[engine], alpha)
            actual = float(true_rul[engine])
            covered += int(lower <= actual <= upper)
            widths.append(upper - lower)

        coverage = covered / len(engine_ids)
        mean_width = float(np.mean(widths))

        rows.append({
            "alpha": alpha,
            "nominal_coverage": alpha,
            "empirical_coverage": coverage,
            "mean_width_cycles": mean_width,
            "number_of_engines": len(engine_ids),
        })

        alpha_label = int(round(alpha * 100))
        metric_summary[f"coverage_{alpha_label}"] = coverage
        metric_summary[f"mean_width_{alpha_label}"] = mean_width

        print(
            f"Coverage {alpha:.0%}: {coverage:.4f} "
            f"({covered}/{len(engine_ids)} engines), "
            f"mean width={mean_width:.4f} cycles"
        )

    # Reliability curve on a grid from 0 to 1.
    curve_alphas = np.linspace(0.0, 1.0, CURVE_POINTS)
    curve_coverages = []

    for alpha in curve_alphas:
        covered = 0
        for engine in engine_ids:
            lower, upper = central_interval(mc_samples[engine], float(alpha))
            actual = float(true_rul[engine])
            covered += int(lower <= actual <= upper)
        curve_coverages.append(covered / len(engine_ids))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    csv_path = os.path.join(
        OUTPUT_DIR, f"calibration_metrics_{run['file_stem']}.csv"
    )
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "alpha",
                "nominal_coverage",
                "empirical_coverage",
                "mean_width_cycles",
                "number_of_engines",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    fig_path = os.path.join(
        FIGURE_DIR, f"reliability_{run['file_stem']}.png"
    )
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(
        curve_alphas,
        curve_coverages,
        marker=".",
        markersize=3,
        label=model_tag,
    )
    ax.plot([0, 1], [0, 1], linestyle="--", label="Ideal calibration")
    ax.set_xlabel("Nominal interval coverage (alpha)")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(f"RUL reliability diagram\n{DATA_SUBSET} - {model_tag}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    print(f"Calibration CSV saved: {csv_path}")
    print(f"Reliability diagram saved: {fig_path}")

    return metric_summary


def main():
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"Prediction folder not found: {DATA_DIR}\n"
            "Run test_all_saved_models.py first."
        )

    runs = discover_model_runs()
    if not runs:
        raise FileNotFoundError(
            f"No complete tagged MC prediction outputs were found in {DATA_DIR}.\n"
            "Run test_all_saved_models.py to generate outputs from saved checkpoints."
        )

    print(f"Found {len(runs)} model(s) with complete MC prediction outputs.")

    summaries = []
    failed = []

    for run in runs:
        try:
            summaries.append(evaluate_model(run))
        except Exception as exc:
            failed.append((run["model_tag"], repr(exc)))
            print(f"ERROR for {run['model_tag']}: {exc}")

    if summaries:
        summary_path = os.path.join(
            OUTPUT_DIR, f"calibration_summary_{DATA_SUBSET}.csv"
        )
        fieldnames = list(summaries[0].keys())

        with open(summary_path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)

        print("\n" + "=" * 90)
        print("COMBINED CALIBRATION SUMMARY")
        print("=" * 90)
        print(f"Saved: {summary_path}")
        print(f"Successfully evaluated: {len(summaries)}")
        print(f"Failed: {len(failed)}")

    for tag, error in failed:
        print(f"  FAILED {tag}: {error}")


if __name__ == "__main__":
    main()

