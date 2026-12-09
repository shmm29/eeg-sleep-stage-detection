"""Compare two training batch sizes for the 900-window single-channel CNN."""

from pathlib import Path
import sys

from collections import Counter
import math

import numpy as np
import torch
from torch.utils.data import TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_cnn_1d as cnn
from src.paths import CNN_INTERMEDIATE, CNN_RESULTS
from src.train_bandpower import selected_features
from src.train_cnn_expanded import SELECTION
from src.train_cnn_neighbor_context import VALIDATION, evaluate
from models.vit_app_worker import CNN_CHECKPOINT

COMPARISON = CNN_RESULTS / "cnn_1d_900_batch_size_validation_comparison.csv"


def datasets():
    train_signals, train_labels = selected_features(SELECTION, cnn.waveform, splits=("train",))
    val_signals, val_labels = selected_features(VALIDATION, cnn.waveform, splits=("validation",))
    train = np.stack(train_signals["train"])
    validation = np.stack(val_signals["validation"])
    if (
        Counter(train_labels["train"]) != dict.fromkeys(cnn.STAGES, 180)
        or Counter(val_labels["validation"]) != dict.fromkeys(cnn.STAGES, 100)
    ):
        raise ValueError("Expected the original 900 training windows and 500 balanced validation windows.")
    mean, scale = float(train.mean()), float(train.std())
    if not np.isfinite([mean, scale]).all() or scale <= 0:
        raise ValueError("Invalid training-only waveform scaling.")
    data = {
        split: TensorDataset(
            cnn.scale_waveforms(waves, mean, scale),
            torch.tensor([cnn.STAGES.index(stage) for stage in labels]),
        )
        for split, waves, labels in (
            ("train", train, train_labels["train"]),
            ("validation", validation, val_labels["validation"]),
        )
    }
    return data, (mean, scale)


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original = torch.load(CNN_CHECKPOINT, map_location="cpu", weights_only=True)
    weights = torch.tensor(original["class_weights"])
    if (
        original["seed"] != cnn.SEED or original["optimizer"] != "SGD"
        or original["starting_learning_rate"] != 0.01
        or weights.tolist() != [1.0, 1.0, 1.0, 1.0, 1.25]
    ):
        raise ValueError("The website checkpoint has unexpected training settings.")
    device = torch.device(original["device"])
    data, scaling = datasets()
    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    results = []
    for batch_size in (16, 32):
        prefix = CNN_INTERMEDIATE / f"cnn_1d_900_batch_{batch_size}"
        training = cnn.run(
            "SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
            initial, data, scaling, device, output_prefix=prefix, class_weights=weights,
            training_batch_size=batch_size,
        )
        metrics = evaluate(prefix.with_suffix(".pt"), f"batch_{batch_size}", 1, data, device)
        updates = math.ceil(len(data["train"]) / batch_size)
        results.append({
            "batch_size": batch_size,
            "training_windows": len(data["train"]),
            "validation_windows": len(data["validation"]),
            "updates_per_epoch": updates,
            "restored_epoch": metrics["best_epoch"],
            "updates_through_restored_epoch": updates * metrics["best_epoch"],
            "epochs_run": training["epochs_run"],
            "macro_f1": metrics["macro_f1"],
            "overall_accuracy": metrics["overall_accuracy"],
            "n1_precision": metrics["precision_N1"],
            "n1_recall": metrics["recall_N1"],
            "rem_recall": metrics["recall_REM"],
            "n1_to_rem": metrics["n1_to_rem"],
            "validation_loss": metrics["validation_loss"],
            "checkpoint": metrics["checkpoint"],
        })
    cnn.write_csv(COMPARISON, tuple(results[0]), results)
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
