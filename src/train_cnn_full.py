"""Train weighted SGD on all scored training windows and compare on validation."""

from pathlib import Path
import sys

import csv
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_cnn_1d as cnn
from src.paths import CNN_INTERMEDIATE, CNN_RESULTS, DATA_DIR
from data.check_recording import load_dataset
from src.train_bandpower import ASSIGNMENTS

PREFIX = CNN_INTERMEDIATE / "cnn_1d_full_weighted_sgd"
COMPARISON = CNN_RESULTS / "cnn_1d_full_training_comparison.csv"
BASELINE = CNN_INTERMEDIATE / "cnn_1d_sgd.pt"


def rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def collect_waveforms():
    assignments = {row["participant_id"]: row["split"] for row in rows(ASSIGNMENTS)}
    train_ids = {participant for participant, split in assignments.items() if split == "train"}
    if len(train_ids) != 18:
        raise ValueError("Expected 18 saved training participants.")
    training = [
        row for row in rows(DATA_DIR / "window_metadata.csv")
        if row["participant_id"] in train_ids
    ]
    validation = []
    for row in rows(cnn.SELECTED_WINDOWS):
        split = assignments[row["participant_id"]]
        if split != row["split"]:
            raise ValueError("Selected rows disagree with saved participant assignments.")
        if split == "validation":
            validation.append(row)
    if len(validation) != 150:
        raise ValueError("Expected the original 150 selected validation windows.")

    requests = defaultdict(dict)
    signals, targets = {}, {}
    for split, selection in (("train", training), ("validation", validation)):
        selection.sort(key=lambda row: (row["recording_id"], float(row["start_seconds"])))
        signals[split] = np.empty((len(selection), cnn.WINDOW_SAMPLES), dtype=np.float32)
        targets[split] = np.empty(len(selection), dtype=np.int64)
        for index, row in enumerate(selection):
            sample = float(row["start_seconds"]) * cnn.SAMPLE_RATE
            start = round(sample)
            recording = row["recording_id"]
            if abs(start - sample) > 1e-6 or start in requests[recording]:
                raise ValueError(f"Invalid or duplicate window in {recording} at {start}.")
            requests[recording][start] = split, index, row

    total, square_total = 0.0, 0.0
    for participant, recording, raw, windows in load_dataset(recording_ids=requests):
        sfreq = raw.info["sfreq"]
        scored = {window.start_sample: window for window in windows}
        recording_requests = requests.pop(recording)
        if assignments[participant] == "train" and recording_requests.keys() != scored.keys():
            raise ValueError(f"The metadata misses scored windows in {recording}.")
        # Read each training EDF once for contiguous access to all requested windows.
        continuous = raw.get_data()[0] if assignments[participant] == "train" else None
        for start, (split, index, row) in recording_requests.items():
            window = scored.get(start)
            if participant != row["participant_id"] or window is None or window.stage != row["stage"]:
                raise ValueError(f"Incorrect window metadata in {recording} at {start}.")
            if continuous is None:
                eeg, = raw.get_data(start=start, stop=window.stop_sample)
            else:
                eeg = continuous[start:window.stop_sample]
            signals[split][index] = cnn.waveform(eeg, sfreq)
            targets[split][index] = cnn.STAGES.index(window.stage)
            if split == "train":
                total += eeg.sum()
                square_total += np.dot(eeg, eeg)
    if requests:
        raise ValueError(f"Missing recordings: {', '.join(sorted(requests))}.")

    readings = signals["train"].size
    mean = float(total / readings)
    scale = float(np.sqrt(square_total / readings - mean**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training waveform scale.")
    return signals, targets, mean, scale


def evaluate(path, name, validation, targets, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = cnn.SleepCNN().to(device)
    model.load_state_dict(saved["model_state_dict"])
    normalized = (validation.astype(np.float64) - saved["input_mean"]) / saved["input_std"]
    dataset = TensorDataset(
        torch.from_numpy(normalized.astype(np.float32))[:, None, :], torch.from_numpy(targets)
    )
    loader = DataLoader(dataset, batch_size=cnn.BATCH_SIZE, shuffle=False)
    loss, actual, predicted = cnn.pass_batches(model, loader, cnn.nn.CrossEntropyLoss(), device)
    if not np.isclose(loss, saved["validation_loss"], atol=1e-6, rtol=0):
        raise ValueError(f"Saved validation loss does not match: {path}.")
    result = {
        "model": name,
        "validation_windows": len(actual),
        "best_epoch": saved["epoch"],
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": cnn.macro_f1(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "cohen_kappa": cohen_kappa_score(actual, predicted, labels=cnn.CLASS_IDS),
    }
    for index, stage in enumerate(cnn.STAGES):
        result[f"recall_{stage}"] = sum(a == p == index for a, p in zip(actual, predicted)) / actual.count(index)
    result["checkpoint"] = str(path)
    return result


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    signals, targets, mean, scale = collect_waveforms()
    validation = signals["validation"].copy()
    data = {}
    for split in ("train", "validation"):
        # Write normalized values back in chunks to keep peak memory bounded.
        waveform = signals[split]
        for start in range(0, len(waveform), 512):
            chunk = waveform[start:start + 512]
            chunk[:] = (chunk.astype(np.float64) - mean) / scale
        data[split] = TensorDataset(torch.from_numpy(waveform)[:, None, :], torch.from_numpy(targets[split]))
    counts = np.bincount(targets["train"], minlength=len(cnn.STAGES))
    if not counts.all():
        raise ValueError("Every stage must be present in the training set.")
    weights = torch.tensor(counts.sum() / (len(cnn.STAGES) * counts), dtype=torch.float32)
    print(f"Training stage counts: {dict(zip(cnn.STAGES, counts.tolist()))}", flush=True)
    print(f"Training loss weights: {dict(zip(cnn.STAGES, weights.tolist()))}", flush=True)
    print(f"Training EEG mean {mean:.9g} V, standard deviation {scale:.9g} V, device {device}", flush=True)

    baseline = evaluate(BASELINE, "Balanced SGD (450 windows)", validation, targets["validation"], device)
    print(f"Saved 450-window model validation accuracy: {baseline['accuracy']:.6f}", flush=True)
    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    cnn.run(
        "SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
        initial, data, (mean, scale), device, output_prefix=PREFIX, class_weights=weights,
    )
    full = evaluate(
        PREFIX.with_suffix(".pt"), f"Weighted SGD ({len(targets['train']):,} windows)",
        validation, targets["validation"], device,
    )
    cnn.write_csv(COMPARISON, tuple(baseline), (baseline, full))
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
