"""Train and validate Sleep-EDF classifiers from a saved window selection."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import CNN_INTERMEDIATE, CNN_RESULTS, DATA_DIR, PARTICIPANT_SPLITS

SELECTED_WINDOWS = DATA_DIR / "selected_windows.csv"
ASSIGNMENTS = PARTICIPANT_SPLITS
STAGES = ("Wake", "N1", "N2", "N3", "REM")
SAMPLE_RATE = 100
WINDOW_SAMPLES = 3000

# Bands use half-open intervals in Hz. The denominator covers [0.5, 30) Hz.
BANDS = (
    ("delta", 0.5, 4),
    ("theta", 4, 8),
    ("alpha", 8, 12),
    ("sigma", 12, 16),
    ("beta", 16, 30),
)


def relative_bandpower(eeg, sfreq):
    """Return delta, theta, alpha, sigma, and beta fractions for one EEG window.

    Welch uses 4-second Hann segments with 50% overlap and constant detrending.
    Equal-width PSD bins are summed within each band and divided by their
    combined power. The fractions are invariant to the EEG amplitude units.
    """
    import numpy as np
    from scipy.signal import welch

    eeg = np.asarray(eeg, dtype=float)
    if sfreq != SAMPLE_RATE or eeg.shape != (WINDOW_SAMPLES,):
        raise ValueError("Expected one 30-second, 3,000-sample window at 100 Hz.")
    if not np.isfinite(eeg).all():
        raise ValueError("EEG samples must be finite.")
    frequencies, density = welch(
        eeg, fs=sfreq, window="hann", nperseg=400, noverlap=200,
        detrend="constant", scaling="density",
    )
    powers = np.array([
        density[(frequencies >= low) & (frequencies < high)].sum()
        for _, low, high in BANDS
    ])
    total = powers.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The window must have positive finite power in [0.5, 30) Hz.")
    return powers / total


def selected_features(path, transform=relative_bandpower, *, include_window_ids=False,
                      splits=("train", "validation")):
    """Apply a transform to each verified EEG window in the requested splits."""
    if not splits or not set(splits) <= {"train", "validation", "test"}:
        raise ValueError("Expected train, validation, or test split names.")
    from data.check_recording import load_dataset

    with ASSIGNMENTS.open(newline="", encoding="utf-8") as source:
        assignments = {}
        for row in csv.DictReader(source):
            participant, split = row["participant_id"], row["split"]
            if participant in assignments or split not in {"train", "validation", "test"}:
                raise ValueError(f"Invalid saved assignment for {participant}.")
            assignments[participant] = split

    by_recording = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"participant_id", "recording_id", "start_seconds", "stage"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected columns: {', '.join(sorted(required))}.")
        for row in reader:
            participant = row["participant_id"]
            split = assignments[participant]
            if row.get("split", split) != split:
                raise ValueError(f"Selection disagrees with saved split for {participant}.")
            if split not in splits:
                continue
            recording = row["recording_id"]
            sample = float(row["start_seconds"]) * SAMPLE_RATE
            start = round(sample)
            if not math.isclose(sample, start, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Start time is off the sample grid in {recording}.")
            if start in by_recording[recording]:
                raise ValueError(f"Duplicate selected window in {recording} at sample {start}.")
            by_recording[recording][start] = participant, split, row["stage"]

    features = {split: [] for split in splits}
    labels = {split: [] for split in splits}
    window_ids = {split: [] for split in splits}
    loaded = set()
    for participant, recording, raw, windows in load_dataset(recording_ids=by_recording):
        loaded.add(recording)
        sfreq = raw.info["sfreq"]
        if sfreq != SAMPLE_RATE:
            raise ValueError(f"{recording} has sampling rate {sfreq:g} Hz.")
        scored = {window.start_sample: window for window in windows}
        for start, (selected_participant, split, stage) in sorted(by_recording[recording].items()):
            window = scored.get(start)
            if participant != selected_participant or window is None or window.stage != stage:
                raise ValueError(f"Selection disagrees with scored metadata for {recording} at {start}.")
            eeg, = raw.get_data(start=start, stop=window.stop_sample)
            features[split].append(transform(eeg, sfreq))
            labels[split].append(stage)
            if include_window_ids:
                window_ids[split].append((participant, recording, start / sfreq))

    missing = by_recording.keys() - loaded
    if missing:
        raise ValueError(f"Selected recordings are missing: {', '.join(sorted(missing))}.")
    if "train" in labels and set(labels["train"]) != set(STAGES):
        raise ValueError("The selected training windows must include all five stages.")
    for split, stages in labels.items():
        if not stages:
            raise ValueError(f"The selection contains no {split} windows.")
    if include_window_ids:
        return features, labels, window_ids
    return features, labels


def main():
    CNN_INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-windows", type=Path, default=SELECTED_WINDOWS)
    args = parser.parse_args()
    if not args.selected_windows.is_file():
        parser.exit(1, f"Missing selected-window CSV: {args.selected_windows}\n")

    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        ConfusionMatrixDisplay, balanced_accuracy_score, cohen_kappa_score, f1_score,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features, labels = selected_features(args.selected_windows)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    models = [
        ("Majority baseline", DummyClassifier(strategy="most_frequent")),
        ("Logistic regression", logistic),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    validation = labels["validation"]
    print("Model,Macro F1,Balanced accuracy,Cohen's kappa")
    for (name, model), ax in zip(models, axes):
        model.fit(features["train"], labels["train"])
        prediction = model.predict(features["validation"])
        macro_f1 = f1_score(validation, prediction, labels=STAGES, average="macro", zero_division=0)
        balanced_accuracy = balanced_accuracy_score(validation, prediction)
        kappa = cohen_kappa_score(validation, prediction, labels=STAGES)
        print(f"{name},{macro_f1:.6f},{balanced_accuracy:.6f},{kappa:.6f}")
        ConfusionMatrixDisplay.from_predictions(
            validation, prediction, labels=STAGES, ax=ax, colorbar=False, cmap="Blues",
        )
        ax.set_title(name)
    figure.suptitle("Sleep-stage validation confusion matrices")
    matrix_path = CNN_RESULTS / "validation_confusion_matrix.png"
    model_path = CNN_INTERMEDIATE / "bandpower_logistic.joblib"
    figure.savefig(matrix_path, dpi=150)
    plt.close(figure)
    joblib.dump(logistic, model_path)
    print(matrix_path)
    print(model_path)


if __name__ == "__main__":
    main()
