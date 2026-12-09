"""Compare one-window and three-window CNNs using matched EEG target epochs."""

from pathlib import Path
import sys

from collections import Counter, defaultdict
import math

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_cnn_1d as cnn
from src.paths import CNN_INTERMEDIATE, CNN_RESULTS, DATA_DIR
from data.check_recording import load_dataset
from src.train_bandpower import ASSIGNMENTS
from src.train_cnn_expanded import SELECTION, window_key
from src.train_cnn_full import rows
from models.vit_app_worker import CNN_CHECKPOINT

VALIDATION = DATA_DIR / "balanced_validation_500.csv"
ELIGIBILITY = CNN_RESULTS / "cnn_1d_neighbor_context_eligibility.csv"
COMPARISON = CNN_RESULTS / "cnn_1d_neighbor_context_comparison.csv"
SPLITS = ("train", "validation")


def load_context():
    assignments = {row["participant_id"]: row["split"] for row in rows(ASSIGNMENTS)}
    selections = {
        "train": [row for row in rows(SELECTION) if row["split"] == "train"],
        "validation": rows(VALIDATION),
    }
    if [len(selections[split]) for split in SPLITS] != [900, 500]:
        raise ValueError("Expected 900 training and 500 validation targets.")
    by_recording = defaultdict(dict)
    seen = set()
    for split, selection in selections.items():
        for row in selection:
            recording, seconds = window_key(row)
            samples = seconds * cnn.SAMPLE_RATE
            start = round(samples)
            identity = recording, start
            if (
                identity in seen or row["split"] != split
                or assignments.get(row["participant_id"]) != split
                or not math.isclose(samples, start, rel_tol=0, abs_tol=1e-6)
            ):
                raise ValueError(f"Invalid context target: {row}.")
            seen.add(identity)
            by_recording[recording][start] = row

    signals = {split: [] for split in SPLITS}
    targets = {split: [] for split in SPLITS}
    for participant, recording, raw, windows in load_dataset(recording_ids=by_recording):
        scored = {window.start_sample: window for window in windows}
        requested = by_recording.pop(recording)
        sfreq = raw.info["sfreq"]
        if sfreq != cnn.SAMPLE_RATE:
            raise ValueError(f"{recording} is not sampled at 100 Hz.")
        for start, row in sorted(requested.items()):
            center = scored.get(start)
            if (
                participant != row["participant_id"] or center is None
                or center.stage != row["stage"] or center.stop_sample - start != cnn.WINDOW_SAMPLES
            ):
                raise ValueError(f"Center label or sample bounds disagree with {row}.")
            first = start - cnn.WINDOW_SAMPLES
            stop = center.stop_sample + cnn.WINDOW_SAMPLES
            if first < 0 or stop > raw.n_times:
                continue
            waveform, = raw.get_data(start=first, stop=stop)
            if waveform.shape != (3 * cnn.WINDOW_SAMPLES,) or not np.isfinite(waveform).all():
                raise ValueError(f"Expected three complete EEG windows for {row}.")
            split = row["split"]
            signals[split].append(waveform.reshape(3, cnn.WINDOW_SAMPLES))
            targets[split].append(center.stage)
    if by_recording:
        raise ValueError(f"Missing requested recordings: {', '.join(sorted(by_recording))}.")

    eligibility = []
    for split in SPLITS:
        requested = Counter(row["stage"] for row in selections[split])
        eligible = Counter(targets[split])
        for stage in cnn.STAGES:
            eligibility.append({
                "split": split, "stage": stage, "requested": requested[stage],
                "eligible": eligible[stage], "excluded": requested[stage] - eligible[stage],
            })
    cnn.write_csv(ELIGIBILITY, tuple(eligibility[0]), eligibility)
    print(ELIGIBILITY.read_text(), end="", flush=True)
    return signals, targets


def evaluate(path, name, channels, data, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = cnn.SleepCNN(channels).to(device)
    model.load_state_dict(saved["model_state_dict"])
    loader = DataLoader(data["validation"], batch_size=cnn.BATCH_SIZE, shuffle=False)
    loss, actual, prediction = cnn.pass_batches(model, loader, torch.nn.CrossEntropyLoss(), device)
    if abs(loss - saved["validation_loss"]) > 1e-6:
        raise ValueError(f"Saved validation loss did not reproduce for {path}.")
    precision, recall, _, _ = precision_recall_fscore_support(
        actual, prediction, labels=cnn.CLASS_IDS, zero_division=0,
    )
    errors = Counter((cnn.STAGES[a], cnn.STAGES[p]) for a, p in zip(actual, prediction))
    return {
        "model": name, "training_targets": len(data["train"]), "validation_targets": len(actual),
        "best_epoch": saved["epoch"], "macro_f1": cnn.macro_f1(actual, prediction),
        "overall_accuracy": accuracy_score(actual, prediction),
        **{f"precision_{stage}": p for stage, p in zip(cnn.STAGES, precision)},
        **{f"recall_{stage}": r for stage, r in zip(cnn.STAGES, recall)},
        "n1_to_rem": errors["N1", "REM"], "wake_to_n1": errors["Wake", "N1"],
        "validation_loss": loss, "checkpoint": str(path),
    }


def main():
    signals, targets = load_context()
    train_centers = np.stack(signals["train"])[:, 1, :]
    mean, std = float(train_centers.mean()), float(train_centers.std())
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Invalid training-only scaling.")
    single, context = {}, {}
    for split in SPLITS:
        waves = np.stack(signals[split])
        normalized = cnn.scale_waveforms(waves.reshape(-1, cnn.WINDOW_SAMPLES), mean, std).reshape(waves.shape)
        labels = torch.tensor([cnn.STAGES.index(stage) for stage in targets[split]])
        single[split] = TensorDataset(normalized[:, 1:2].contiguous(), labels)
        context[split] = TensorDataset(normalized, labels)

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original = torch.load(CNN_CHECKPOINT, map_location="cpu", weights_only=True)
    device = torch.device(original["device"])
    weights = torch.tensor(original["class_weights"])
    if (
        original["optimizer"] != "SGD" or original["starting_learning_rate"] != 0.01
        or original["seed"] != cnn.SEED or original["stages"] != list(cnn.STAGES)
        or weights.tolist() != [1.0, 1.0, 1.0, 1.0, 1.25]
    ):
        raise ValueError("The website checkpoint has unexpected training settings.")
    cnn.seed_all()
    single_init = cnn.SleepCNN().state_dict()
    cnn.seed_all()
    context_init = cnn.SleepCNN(3).state_dict()
    # Only the first convolution has a different weight shape. Start the
    # other layers, including the first convolution's bias, identically.
    context_init.update({key: value for key, value in single_init.items()
                         if value.shape == context_init[key].shape})

    metrics = []
    for name, channels, data, initial in (
        ("single_window", 1, single, single_init),
        ("neighbor_context", 3, context, context_init),
    ):
        prefix = CNN_INTERMEDIATE / f"cnn_1d_matched_{name}"
        cnn.run(
            "SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
            initial, data, (mean, std), device, output_prefix=prefix,
            class_weights=weights, input_channels=channels,
        )
        metrics.append(evaluate(prefix.with_suffix(".pt"), name, channels, data, device))
    cnn.write_csv(COMPARISON, tuple(metrics[0]), metrics)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
