"""Train a balanced 1,500-window CNN and compare it with the website batch-16 model."""

from pathlib import Path
import sys

from collections import Counter, defaultdict
from random import Random

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_cnn_1d as cnn
from src.paths import CNN_INTERMEDIATE, CNN_RESULTS, DATA_DIR
from data.select_windows import FIELDS, METADATA
from src.train_bandpower import ASSIGNMENTS, selected_features
from src.train_cnn_expanded import SELECTION as ORIGINAL_SELECTION, window_key
from src.train_cnn_full import rows
from src.train_cnn_neighbor_context import VALIDATION as BALANCED_VALIDATION

SEED = 42
ADDITIONS_PER_STAGE = 120
SELECTION = DATA_DIR / "selected_windows_1500.csv"
PREFIX = CNN_INTERMEDIATE / "cnn_1d_1500_batch_16"
COMPARISON = CNN_RESULTS / "cnn_1d_1500_vs_900_batch16_validation_comparison.csv"
BASELINE_900 = CNN_INTERMEDIATE / "cnn_1d_900_batch_16.pt"


def expand_selection(
    original_path=ORIGINAL_SELECTION, output_path=SELECTION, *,
    original_per_stage=180, additions_per_stage=ADDITIONS_PER_STAGE,
):
    original = rows(original_path)
    train = [row for row in original if row["split"] == "train"]
    assignments = {row["participant_id"]: row["split"] for row in rows(ASSIGNMENTS)}
    train_ids = {participant for participant, split in assignments.items() if split == "train"}
    seen = {window_key(row) for row in original}
    if (
        len(train_ids) != 18 or {row["participant_id"] for row in train} != train_ids
        or Counter(row["stage"] for row in train) != dict.fromkeys(cnn.STAGES, original_per_stage)
        or len(seen) != len(original)
        or any(assignments.get(row["participant_id"]) != row["split"] for row in original)
    ):
        raise ValueError("The source selection does not match the expected stage counts or participant assignments.")

    pools = {stage: defaultdict(list) for stage in cnn.STAGES}
    for row in rows(METADATA):
        key = window_key(row)
        if row["participant_id"] in train_ids and key not in seen:
            pools[row["stage"]][row["participant_id"]].append({**row, "split": "train"})
            seen.add(key)

    rng = Random(SEED)
    additions = []
    for stage in cnn.STAGES:
        by_participant = pools[stage]
        for participant in sorted(by_participant):
            by_participant[participant].sort(key=window_key)
            rng.shuffle(by_participant[participant])
        remaining = additions_per_stage
        while remaining:
            eligible = sorted(participant for participant, pool in by_participant.items() if pool)
            if not eligible:
                raise ValueError(f"Insufficient unused {stage} training windows.")
            rng.shuffle(eligible)
            take = min(remaining, len(eligible))
            additions.extend(by_participant[participant].pop() for participant in eligible[:take])
            remaining -= take

    cnn.write_csv(output_path, FIELDS, original + additions)
    expanded = rows(output_path)
    if expanded[:len(original)] != original or len({window_key(row) for row in expanded}) != len(expanded):
        raise ValueError("The new selection changed a saved row or duplicated a window.")
    print(f"Added by stage: {dict(Counter(row['stage'] for row in additions))}", flush=True)
    print(f"Added by participant: {dict(sorted(Counter(row['participant_id'] for row in additions).items()))}", flush=True)


def read_waveforms(path, split, count):
    signals, labels = selected_features(path, cnn.waveform, splits=(split,))
    if len(signals[split]) != count:
        raise ValueError(f"Expected {count} {split} windows from {path}.")
    return np.stack(signals[split]), torch.tensor([cnn.STAGES.index(stage) for stage in labels[split]])


def dataset(signals_and_labels, scaling):
    signals, labels = signals_and_labels
    return TensorDataset(cnn.scale_waveforms(signals, *scaling), labels)


def evaluate(path, count, validation, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = cnn.SleepCNN().to(device)
    model.load_state_dict(saved["model_state_dict"])
    scaling = saved["input_mean"], saved["input_std"]
    results = []
    for name, signals_and_labels in validation.items():
        loader = DataLoader(dataset(signals_and_labels, scaling), batch_size=cnn.BATCH_SIZE, shuffle=False)
        loss, actual, prediction = cnn.pass_batches(model, loader, cnn.nn.CrossEntropyLoss(), device)
        if name == "balanced_500" and abs(loss - saved["validation_loss"]) > 1e-6:
            raise ValueError(f"Checkpoint-selection loss did not reproduce for {path}.")
        n1, rem = (cnn.STAGES.index(stage) for stage in ("N1", "REM"))
        precision, recall, _, support = precision_recall_fscore_support(
            actual, prediction, labels=cnn.CLASS_IDS, zero_division=0,
        )
        results.append({
            "training_windows": count,
            "validation_set": name,
            "validation_windows": len(actual),
            "restored_epoch": saved["epoch"],
            "macro_f1": cnn.macro_f1(actual, prediction),
            "overall_accuracy": accuracy_score(actual, prediction),
            "n1_precision": precision[n1],
            "n1_recall": recall[n1],
            "n1_correct": sum(a == p == n1 for a, p in zip(actual, prediction)),
            "n1_predicted": prediction.count(n1),
            "n1_expert": int(support[n1]),
            "rem_precision": precision[rem],
            "rem_recall": recall[rem],
            "rem_correct": sum(a == p == rem for a, p in zip(actual, prediction)),
            "rem_predicted": prediction.count(rem),
            "rem_expert": int(support[rem]),
            "checkpoint": str(path),
        })
    return results


def main():
    expand_selection()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original = torch.load(BASELINE_900, map_location="cpu", weights_only=True)
    weights = torch.tensor(original["class_weights"])
    if (
        original["optimizer"] != "SGD" or original["starting_learning_rate"] != 0.01
        or original["seed"] != cnn.SEED or original["training_batch_size"] != 16
        or original["stages"] != list(cnn.STAGES)
        or weights.tolist() != [1.0, 1.0, 1.0, 1.0, 1.25]
    ):
        raise ValueError("The website checkpoint has unexpected training settings.")
    device = torch.device(original["device"])
    training = read_waveforms(SELECTION, "train", 1500)
    validation = {
        "original_150": read_waveforms(ORIGINAL_SELECTION, "validation", 150),
        "balanced_500": read_waveforms(BALANCED_VALIDATION, "validation", 500),
    }
    waves = training[0]
    scaling = float(waves.mean()), float(waves.std())
    if not np.isfinite(scaling).all() or scaling[1] <= 0:
        raise ValueError("Invalid training-only waveform scaling.")
    data = {
        "train": dataset(training, scaling),
        "validation": dataset(validation["balanced_500"], scaling),
    }
    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    cnn.run(
        "SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
        initial, data, scaling, device, output_prefix=PREFIX,
        class_weights=weights, training_batch_size=16,
    )
    comparison = evaluate(BASELINE_900, 900, validation, device)
    comparison += evaluate(PREFIX.with_suffix(".pt"), 1500, validation, device)
    cnn.write_csv(COMPARISON, tuple(comparison[0]), comparison)
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
