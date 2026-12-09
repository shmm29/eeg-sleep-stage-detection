"""Add 45 training-only N1 windows and compare the resulting CNN on validation."""

from pathlib import Path
import sys

from collections import Counter, defaultdict
from random import Random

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
from models.vit_app_worker import CNN_CHECKPOINT

SEED = 42
ADDITIONAL_N1 = 45
SELECTION = DATA_DIR / "selected_windows_945_n1.csv"
PREFIX = CNN_INTERMEDIATE / "cnn_1d_945_extra_n1_rem_weight_1p25_sgd"
COMPARISON = CNN_RESULTS / "cnn_1d_945_extra_n1_validation_comparison.csv"


def expand_selection():
    original = rows(ORIGINAL_SELECTION)
    original_train = [row for row in original if row["split"] == "train"]
    assignments = {row["participant_id"]: row["split"] for row in rows(ASSIGNMENTS)}
    train_ids = {participant for participant, split in assignments.items() if split == "train"}
    seen = {window_key(row) for row in original}
    if (
        len(train_ids) != 18
        or {row["participant_id"] for row in original_train} != train_ids
        or Counter(row["stage"] for row in original_train) != dict.fromkeys(cnn.STAGES, 180)
        or len(seen) != len(original)
        or any(assignments.get(row["participant_id"]) != row["split"] for row in original)
    ):
        raise ValueError("Expected the original 900-window selection and saved participant splits.")

    available = defaultdict(list)
    for row in rows(METADATA):
        key = window_key(row)
        if row["participant_id"] in train_ids and row["stage"] == "N1" and key not in seen:
            available[row["participant_id"]].append({**row, "split": "train"})
            seen.add(key)

    rng = Random(SEED)
    for participant in sorted(available):
        rng.shuffle(available[participant])
    additions = []
    while len(additions) < ADDITIONAL_N1:
        eligible = sorted(participant for participant, pool in available.items() if pool)
        if not eligible:
            raise ValueError("Insufficient unused N1 windows in the training split.")
        rng.shuffle(eligible)
        for participant in eligible[:ADDITIONAL_N1 - len(additions)]:
            additions.append(available[participant].pop())

    cnn.write_csv(SELECTION, FIELDS, original + additions)
    saved = rows(SELECTION)
    if saved[:len(original)] != original or len({window_key(row) for row in saved}) != len(saved):
        raise ValueError("Expanded CSV changed an original row or contains duplicate windows.")
    counts = Counter(row["participant_id"] for row in additions)
    print(f"Seed {SEED}. N1 additions by participant: {dict(sorted(counts.items()))}", flush=True)
    print(SELECTION, flush=True)


def evaluate(path, dataset, device, training_windows):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = cnn.SleepCNN().to(device)
    model.load_state_dict(saved["model_state_dict"])
    loader = DataLoader(dataset, batch_size=cnn.BATCH_SIZE, shuffle=False)
    loss, actual, predicted = cnn.pass_batches(model, loader, cnn.nn.CrossEntropyLoss(), device)
    if abs(loss - saved["validation_loss"]) > 1e-6:
        raise ValueError(f"Validation loss did not reproduce for {path}.")
    matrix = Counter((cnn.STAGES[a], cnn.STAGES[p]) for a, p in zip(actual, predicted))
    correct = matrix["N1", "N1"]
    expert_n1 = sum(matrix["N1", stage] for stage in cnn.STAGES)
    predicted_n1 = sum(matrix[stage, "N1"] for stage in cnn.STAGES)
    return {
        "training_windows": training_windows,
        "validation_windows": len(actual),
        "best_epoch": saved["epoch"],
        "macro_f1": cnn.macro_f1(actual, predicted),
        "n1_precision": correct / predicted_n1 if predicted_n1 else "",
        "n1_recall": correct / expert_n1 if expert_n1 else "",
        "n1_true_positives": correct,
        "n1_predictions": predicted_n1,
        "expert_n1_windows": expert_n1,
        "n1_to_rem": matrix["N1", "REM"],
        "wake_to_n1": matrix["Wake", "N1"],
        "expert_wake_windows": sum(matrix["Wake", stage] for stage in cnn.STAGES),
        "checkpoint": str(path),
    }


def main():
    expand_selection()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original = torch.load(CNN_CHECKPOINT, map_location="cpu", weights_only=True)
    if (
        original["class_weights"] != [1.0, 1.0, 1.0, 1.0, 1.25]
        or original["optimizer"] != "SGD" or original["starting_learning_rate"] != 0.01
        or original["stages"] != list(cnn.STAGES) or original["seed"] != cnn.SEED
    ):
        raise ValueError("The saved comparison checkpoint does not match the planned settings.")
    device = torch.device(original["device"])
    data, mean, scale = cnn.datasets(SELECTION)
    if len(data["train"]) != 945 or len(data["validation"]) != 150:
        raise ValueError("Expected 945 training windows and the original 150 validation windows.")
    validation, stages = selected_features(ORIGINAL_SELECTION, cnn.waveform, splits=("validation",))
    validation_targets = torch.tensor([cnn.STAGES.index(stage) for stage in stages["validation"]])
    if not torch.equal(validation_targets, data["validation"].tensors[1]):
        raise ValueError("Validation labels differ between runs.")
    original_validation = TensorDataset(
        cnn.scale_waveforms(validation["validation"], original["input_mean"], original["input_std"]),
        validation_targets,
    )
    baseline = evaluate(CNN_CHECKPOINT, original_validation, device, 900)

    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    cnn.run(
        "SGD", torch.optim.SGD, {"lr": original["starting_learning_rate"], "momentum": 0.9},
        initial, data, (mean, scale), device, output_prefix=PREFIX,
        class_weights=torch.tensor(original["class_weights"]),
    )
    expanded = evaluate(PREFIX.with_suffix(".pt"), data["validation"], device, 945)
    cnn.write_csv(COMPARISON, tuple(baseline), (baseline, expanded))
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
