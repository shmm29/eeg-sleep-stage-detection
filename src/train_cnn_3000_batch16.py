"""Expand the balanced training selection and compare three batch-16 CNNs."""

from pathlib import Path
import sys

from collections import Counter
import math

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import CNN_INTERMEDIATE, CNN_RESULTS, DATA_DIR
from src import train_cnn_1d as cnn
from src import train_cnn_1500_batch16 as previous

SELECTION = DATA_DIR / "selected_windows_3000.csv"
PREFIX = CNN_INTERMEDIATE / "cnn_1d_3000_batch_16"
COMPARISON = CNN_RESULTS / "cnn_1d_3000_vs_1500_vs_900_batch16_validation_comparison.csv"


def train_batch16(selection, count, prior_path, prefix, balanced_validation):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    prior = torch.load(prior_path, map_location="cpu", weights_only=True)
    weights = torch.tensor(prior["class_weights"])
    if (
        prior["optimizer"] != "SGD" or prior["starting_learning_rate"] != 0.01
        or prior["seed"] != cnn.SEED or prior["training_batch_size"] != 16
        or prior["stages"] != list(cnn.STAGES) or prior.get("input_channels", 1) != 1
        or weights.tolist() != [1.0, 1.0, 1.0, 1.0, 1.25]
    ):
        raise ValueError(f"{prior_path} has unexpected model or training settings.")
    device = torch.device(prior["device"])
    training = previous.read_waveforms(selection, "train", count)
    waves = training[0]
    scaling = float(waves.mean()), float(waves.std())
    if not np.isfinite(scaling).all() or scaling[1] <= 0:
        raise ValueError("Invalid training-only waveform scaling.")
    data = {
        "train": previous.dataset(training, scaling),
        "validation": previous.dataset(balanced_validation, scaling),
    }
    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    cnn.run(
        "SGD", torch.optim.SGD, {"lr": prior["starting_learning_rate"], "momentum": 0.9},
        initial, data, scaling, device, output_prefix=prefix,
        class_weights=weights, training_batch_size=prior["training_batch_size"],
    )
    return device


def compare_checkpoints(models, validation, device):
    comparison = []
    for count, path in models:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        batch_size = saved["training_batch_size"]
        if batch_size != 16:
            raise ValueError(f"Inconsistent batch size in {path}.")
        updates_per_epoch = math.ceil(count / batch_size)
        for row in previous.evaluate(path, count, validation, device):
            row["updates_per_epoch"] = updates_per_epoch
            row["updates_through_restored_checkpoint"] = updates_per_epoch * row["restored_epoch"]
            comparison.append(row)
    return comparison


def main():
    previous.expand_selection(previous.SELECTION, SELECTION, original_per_stage=300, additions_per_stage=300)
    training_rows = [row for row in previous.rows(SELECTION) if row["split"] == "train"]
    if (
        len({previous.window_key(row) for row in training_rows}) != 3000
        or Counter(row["stage"] for row in training_rows) != dict.fromkeys(cnn.STAGES, 600)
        or len({row["participant_id"] for row in training_rows}) != 18
    ):
        raise ValueError("Expected 3,000 unique training windows, 600 per stage, from 18 participants.")
    print(f"Verified 3,000 unique training rows (600 per stage): {SELECTION}", flush=True)
    prior_path = previous.PREFIX.with_suffix(".pt")
    validation = {
        "original_150": previous.read_waveforms(previous.ORIGINAL_SELECTION, "validation", 150),
        "balanced_500": previous.read_waveforms(previous.BALANCED_VALIDATION, "validation", 500),
    }
    device = train_batch16(SELECTION, 3000, prior_path, PREFIX, validation["balanced_500"])
    comparison = compare_checkpoints(
        ((900, previous.BASELINE_900), (1500, prior_path), (3000, PREFIX.with_suffix(".pt"))),
        validation, device,
    )
    cnn.write_csv(COMPARISON, tuple(comparison[0]), comparison)
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
