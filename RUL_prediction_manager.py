"""
Build RUL probability distributions for every model with saved MC test outputs.

The script discovers tagged prediction files in data/FD001 automatically.
It does not load .keras checkpoints; test_all_saved_models.py creates the
tagged MC prediction files from the saved checkpoints.
"""

import os
import glob
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_SUBSET = "FD001"
DATA_FOLDER = os.path.join(".", "data", DATA_SUBSET)
PDF_FOLDER = os.path.join(".", "data", "PDF")

ENGINE_TO_PLOT = "FD001_1"
R_EARLY = 125
MIN_MAX_RUL = 200

PLOT_VIOLINS = True
LOG_ENGINE_DATA = False


SUFFIX_TRUE = "_test_engine_true_RUL"
SUFFIX_MEAN = "_test_engine_mean_prediction"
SUFFIX_SAMPLES = "_test_engine_all_predictions"


def load_pickle_file(file_path):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Required prediction file was not found:\n{file_path}")
    with open(file_path, "rb") as file:
        return pickle.load(file)


def discover_model_runs():
    """Find model tags for which all three MC output files are available."""
    pattern = os.path.join(DATA_FOLDER, f"{DATA_SUBSET}_*{SUFFIX_SAMPLES}")
    sample_files = sorted(glob.glob(pattern))

    runs = []
    incomplete = []

    for sample_path in sample_files:
        file_stem = os.path.basename(sample_path)[:-len(SUFFIX_SAMPLES)]
        prefix = f"{DATA_SUBSET}_"

        if not file_stem.startswith(prefix):
            continue

        model_tag = file_stem[len(prefix):]
        true_path = os.path.join(DATA_FOLDER, file_stem + SUFFIX_TRUE)
        mean_path = os.path.join(DATA_FOLDER, file_stem + SUFFIX_MEAN)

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


def validate_engine_dictionaries(true_rul, mean_prediction, all_predictions, model_tag):
    if not (
        set(true_rul) == set(mean_prediction) == set(all_predictions)
    ):
        raise ValueError(
            f"Engine IDs do not match across the three files for {model_tag}."
        )

    if not true_rul:
        raise ValueError(f"No test engines found for {model_tag}.")


def build_pdf_dataframe(true_rul, mean_prediction, all_predictions, model_tag):
    """Build one discrete RUL PDF row for every test engine."""
    observed_max = max(
        float(np.max(np.asarray(values, dtype=float)))
        for values in all_predictions.values()
    )
    pdf_max_rul = max(int(MIN_MAX_RUL), int(np.ceil(observed_max)))

    columns = [
        "engine_name",
        "subset",
        "model_tag",
        "true_rul",
        "true_rul_R_early",
        "mean_rul",
    ] + list(range(0, pdf_max_rul + 1))

    records = []

    for engine_name in true_rul:
        actual = float(true_rul[engine_name])
        mean_value = float(mean_prediction[engine_name])
        predictions = np.asarray(
            all_predictions[engine_name], dtype=float
        ).reshape(-1)

        if predictions.size == 0:
            raise ValueError(
                f"Engine {engine_name} has an empty MC prediction array "
                f"for {model_tag}."
            )
        if not np.all(np.isfinite(predictions)):
            raise ValueError(
                f"Engine {engine_name} has NaN/Inf predictions for {model_tag}."
            )
        if np.any(predictions < 0):
            raise ValueError(
                f"Engine {engine_name} has negative RUL predictions for {model_tag}."
            )

        pdf = {
            k: float(np.mean((predictions >= k) & (predictions < k + 1)))
            for k in range(pdf_max_rul + 1)
        }

        record = {
            "engine_name": engine_name,
            "subset": DATA_SUBSET,
            "model_tag": model_tag,
            "true_rul": actual,
            "true_rul_R_early": min(float(R_EARLY), actual),
            "mean_rul": mean_value,
        }
        record.update(pdf)
        records.append(record)

        if LOG_ENGINE_DATA:
            print(
                f"  {engine_name}: true={actual:.2f}, "
                f"mean={mean_value:.2f}, MC={predictions.size}, "
                f"PDF sum={sum(pdf.values()):.4f}"
            )

    return pd.DataFrame.from_records(records, columns=columns), pdf_max_rul


def plot_engine_violin(
    model_tag, true_rul, mean_prediction, all_predictions
):
    """Plot one test engine's MC distribution for a particular model."""
    if ENGINE_TO_PLOT not in true_rul:
        print(
            f"  Violin plot skipped for {model_tag}: "
            f"{ENGINE_TO_PLOT} is not present."
        )
        return

    predictions = np.asarray(
        all_predictions[ENGINE_TO_PLOT], dtype=float
    ).reshape(-1)
    actual = float(true_rul[ENGINE_TO_PLOT])
    predicted_mean = float(mean_prediction[ENGINE_TO_PLOT])

    fig, ax = plt.subplots(figsize=(8, 6))
    violin = ax.violinplot(
        [predictions],
        positions=[1],
        showmeans=False,
        showmedians=True,
        showextrema=True,
        widths=0.7,
    )

    for body in violin["bodies"]:
        body.set_alpha(0.55)

    for part in ("cbars", "cmins", "cmaxes", "cmedians"):
        violin[part].set_linewidth(1.2)

    ax.axhline(actual, linewidth=2.2, label="True RUL")
    ax.axhline(
        predicted_mean,
        linewidth=2.2,
        linestyle="--",
        label="Mean predicted RUL",
    )
    ax.set_xticks([1])
    ax.set_xticklabels(["MC predictions"])
    ax.set_ylabel("RUL (flight cycles)")
    ax.set_title(f"RUL distribution: {ENGINE_TO_PLOT}\n{model_tag}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    output_dir = os.path.join(".", "figures", "violin_plots")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(
        output_dir,
        f"rul_distribution_{ENGINE_TO_PLOT}_{model_tag}.png",
    )
    fig.savefig(output_file, dpi=300)
    plt.close(fig)
    print(f"  Violin plot saved: {output_file}")


def process_model_run(run):
    model_tag = run["model_tag"]
    print("\n" + "=" * 85)
    print(f"Processing model: {model_tag}")
    print("=" * 85)

    true_rul = load_pickle_file(run["true"])
    mean_prediction = load_pickle_file(run["mean"])
    all_predictions = load_pickle_file(run["samples"])

    validate_engine_dictionaries(
        true_rul, mean_prediction, all_predictions, model_tag
    )

    pdf_dataframe, pdf_max_rul = build_pdf_dataframe(
        true_rul, mean_prediction, all_predictions, model_tag
    )

    os.makedirs(PDF_FOLDER, exist_ok=True)
    pdf_output_path = os.path.join(
        PDF_FOLDER, f"pdf_{run['file_stem']}"
    )
    with open(pdf_output_path, "wb") as file:
        pickle.dump(pdf_dataframe, file)

    print(f"Loaded test engines: {len(true_rul)}")
    print(f"MC passes per engine: "
          f"{len(np.asarray(next(iter(all_predictions.values()))).reshape(-1))}")
    print(f"PDF support: 0 to {pdf_max_rul} cycles")
    print(f"PDF dataframe saved: {pdf_output_path}")

    if PLOT_VIOLINS:
        plot_engine_violin(
            model_tag, true_rul, mean_prediction, all_predictions
        )


def main():
    if not os.path.isdir(DATA_FOLDER):
        raise FileNotFoundError(
            f"Prediction folder not found: {DATA_FOLDER}\n"
            "Run test_all_saved_models.py first."
        )

    runs = discover_model_runs()
    if not runs:
        raise FileNotFoundError(
            f"No complete tagged MC prediction outputs were found in {DATA_FOLDER}.\n"
            "Run test_all_saved_models.py to generate outputs for the saved checkpoints."
        )

    print(f"Found {len(runs)} model(s) with complete MC prediction outputs.")

    successful = []
    failed = []

    for run in runs:
        try:
            process_model_run(run)
            successful.append(run["model_tag"])
        except Exception as exc:
            failed.append((run["model_tag"], repr(exc)))
            print(f"ERROR for {run['model_tag']}: {exc}")

    print("\n" + "=" * 85)
    print("RUL PDF GENERATION SUMMARY")
    print("=" * 85)
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    for tag, error in failed:
        print(f"  FAILED {tag}: {error}")


if __name__ == "__main__":
    main()
