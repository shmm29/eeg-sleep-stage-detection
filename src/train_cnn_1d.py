"""Compare AdamW and SGD on the selected raw Sleep-EDF waveforms."""

from pathlib import Path
import sys

import argparse
import csv
import math
import platform
import random

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import CNN_INTERMEDIATE, CNN_RESULTS
from src.train_bandpower import SAMPLE_RATE, SELECTED_WINDOWS, STAGES, WINDOW_SAMPLES, selected_features

SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 50
STOP_PATIENCE = 8
METRICS_PATH = CNN_RESULTS / "cnn_1d_validation_metrics.csv"
SWEEP_METRICS_PATH = CNN_RESULTS / "cnn_1d_lr_sweep_validation_metrics.csv"
HISTORY_FIELDS = ("epoch", "train_loss", "validation_loss", "validation_macro_f1", "learning_rate")
METRIC_FIELDS = ("macro_f1", "balanced_accuracy", "cohen_kappa")
CLASS_IDS = tuple(range(len(STAGES)))


class SleepCNN(nn.Sequential):
    """Classify aligned input channels of 3,000 waveform readings each."""

    def __init__(self, input_channels=1):
        super().__init__(
            nn.Conv1d(input_channels, 16, kernel_size=25, stride=4, padding=12),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(32, len(STAGES)),
        )


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def select_device():
    if platform.system() == "Darwin" and platform.machine() == "arm64" and torch.backends.mps.is_available():
        try:
            device = torch.device("mps")
            model = SleepCNN().to(device)
            inputs = torch.zeros(2, 1, WINDOW_SAMPLES, device=device)
            targets = torch.zeros(2, dtype=torch.long, device=device)
            nn.CrossEntropyLoss()(model(inputs), targets).backward()
            torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0).step()
            torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0).step()
            torch.mps.synchronize()
            return device
        except (RuntimeError, NotImplementedError) as error:
            print(f"MPS probe failed, using CPU. {error}", flush=True)
    return torch.device("cpu")


def waveform(eeg, sfreq):
    if sfreq != SAMPLE_RATE or eeg.shape != (WINDOW_SAMPLES,) or not np.isfinite(eeg).all():
        raise ValueError("Expected 3,000 finite EEG readings at 100 Hz.")
    return eeg


def scale_waveforms(values, mean, scale):
    """Apply saved training statistics and add the CNN channel dimension."""
    values = (np.asarray(values, dtype=np.float64) - mean) / scale
    return torch.from_numpy(values.astype(np.float32))[:, None, :]


def datasets(selection=SELECTED_WINDOWS):
    signals, labels = selected_features(selection, transform=waveform)
    train = np.asarray(signals["train"], dtype=np.float64)
    mean, scale = float(train.mean()), float(train.std())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training waveform standard deviation must be positive and finite.")
    result = {}
    for split in ("train", "validation"):
        inputs = scale_waveforms(signals[split], mean, scale)
        targets = torch.tensor([STAGES.index(stage) for stage in labels[split]], dtype=torch.long)
        result[split] = TensorDataset(inputs, targets)
    return result, mean, scale


def pass_batches(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    actual, predicted = [], []
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            else:
                actual.extend(targets.cpu().tolist())
                predicted.extend(logits.argmax(dim=1).cpu().tolist())
            loss_total += loss.item() * len(targets)
    return loss_total / len(loader.dataset), actual, predicted


def macro_f1(actual, predicted):
    return f1_score(actual, predicted, labels=CLASS_IDS, average="macro", zero_division=0)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_curves(history, name, path):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for field, label in (("train_loss", "Train"), ("validation_loss", "Validation")):
        axes[0].plot(epochs, [row[field] for row in history], label=label)
    axes[0].legend()
    axes[0].set_ylabel("Cross-entropy")
    axes[1].plot(epochs, [row["validation_macro_f1"] for row in history])
    axes[1].set_ylabel("Validation macro F1")
    axes[2].step(epochs, [row["learning_rate"] for row in history], where="post")
    axes[2].set_ylabel("Learning rate")
    for ax in axes:
        ax.set_xlabel("Epoch")
    figure.suptitle(f"1D CNN training with {name}")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run(name, optimizer_class, options, initial_state, data, scaling, device, *, sweep=False,
        output_prefix=None, class_weights=None, input_channels=1, training_batch_size=BATCH_SIZE,
        results_dir=CNN_RESULTS):
    seed_all()
    model = SleepCNN(input_channels).to(device)
    model.load_state_dict(initial_state)
    optimizer = optimizer_class(model.parameters(), weight_decay=0, **options)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3)
    loss_fn = nn.CrossEntropyLoss()
    training_loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device)) if class_weights is not None else loss_fn
    train_loader = DataLoader(
        data["train"], batch_size=training_batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(data["validation"], batch_size=BATCH_SIZE, shuffle=False)
    rate = options["lr"]
    label = f"{name} (LR {rate:g})" if sweep else name
    prefix = f"cnn_1d_{name.lower()}"
    if sweep:
        prefix += f"_lr_{rate}"
    output_prefix = output_prefix if output_prefix is not None else CNN_INTERMEDIATE / prefix
    checkpoint = output_prefix.parent / f"{output_prefix.name}.pt"
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / f"{output_prefix.name}_epochs.csv"
    curves_path = results_dir / f"{output_prefix.name}_training_curves.png"
    matrix_path = results_dir / f"{output_prefix.name}_validation_confusion_matrix.png"
    history = []
    best_loss = float("inf")
    stale = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss, _, _ = pass_batches(model, train_loader, training_loss_fn, device, optimizer)
        val_loss, actual, predicted = pass_batches(model, validation_loader, loss_fn, device)
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError(f"{name} produced a non-finite loss at epoch {epoch}.")
        val_f1 = macro_f1(actual, predicted)
        history.append(dict(zip(HISTORY_FIELDS, (epoch, train_loss, val_loss, val_f1, lr))))
        print(
            f"{label} epoch {epoch:02d}  train loss {train_loss:.6f}  "
            f"validation loss {val_loss:.6f}  macro F1 {val_f1:.6f}  LR {lr:.6g}",
            flush=True,
        )
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            torch.save({
                "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "epoch": epoch,
                "validation_loss": val_loss,
                "input_mean": scaling[0],
                "input_std": scaling[1],
                "stages": list(STAGES),
                "device": str(device),
                "optimizer": name,
                "starting_learning_rate": rate,
                "seed": SEED,
                "training_batch_size": training_batch_size,
                **({"input_channels": input_channels} if input_channels != 1 else {}),
                **({"class_weights": class_weights.tolist()} if class_weights is not None else {}),
            }, checkpoint)
        else:
            stale += 1
            if stale >= STOP_PATIENCE:
                break

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    _, actual, predicted = pass_batches(model, validation_loader, loss_fn, device)
    figure, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=CLASS_IDS, display_labels=STAGES, cmap="Blues", ax=ax,
    )
    ax.set_title(f"{label} validation confusion matrix")
    figure.savefig(matrix_path, dpi=150)
    plt.close(figure)
    save_curves(history, label, curves_path)
    write_csv(history_path, HISTORY_FIELDS, history)
    print(f"{label} restored epoch {saved['epoch']} of {len(history)}", flush=True)
    for path in (checkpoint, history_path, curves_path, matrix_path):
        print(path, flush=True)
    metrics = {
        "model": f"1D CNN ({name})",
        "optimizer": name,
        "split": "validation",
        "device": str(device),
        "best_epoch": saved["epoch"],
        "epochs_run": len(history),
        "macro_f1": macro_f1(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "cohen_kappa": cohen_kappa_score(actual, predicted, labels=CLASS_IDS),
    }
    if sweep:
        metrics.update(starting_learning_rate=rate, checkpoint=str(checkpoint))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--starting-learning-rate", type=float, nargs="+", metavar="RATE",
        help="Run SGD with momentum 0.9 at the given rates on the original SGD device.",
    )
    rates = parser.parse_args().starting_learning_rate
    if rates and (len(set(rates)) != len(rates) or any(not math.isfinite(r) or r <= 0 for r in rates)):
        parser.error("starting learning rates must be distinct, positive, finite numbers")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if rates:
        original = torch.load(CNN_INTERMEDIATE / "cnn_1d_sgd.pt", map_location="cpu", weights_only=True)
        device = torch.device(original["device"])
    else:
        device = select_device()
    print(f"PyTorch {torch.__version__}, device {device}", flush=True)
    data, mean, scale = datasets()
    print(f"Training windows {len(data['train'])}, validation windows {len(data['validation'])}", flush=True)
    seed_all()
    initial_state = SleepCNN().state_dict()
    if rates:
        rows = [
            run("SGD", torch.optim.SGD, {"lr": rate, "momentum": 0.9},
                initial_state, data, (mean, scale), device, sweep=True)
            for rate in rates
        ]
        write_csv(SWEEP_METRICS_PATH, tuple(rows[0]), rows)
        print("Starting LR,Macro F1,Balanced accuracy,Cohen's kappa,Restored epoch")
        for row in rows:
            scores = ",".join(f"{row[field]:.6f}" for field in METRIC_FIELDS)
            print(f"{row['starting_learning_rate']:g},{scores},{row['best_epoch']}")
        best = max(rows, key=lambda row: row["macro_f1"])
        print(f"Winning starting LR {best['starting_learning_rate']:g}")
        print(best["checkpoint"])
        print(SWEEP_METRICS_PATH)
        return

    settings = (
        ("AdamW", torch.optim.AdamW, {"lr": 0.001}),
        ("SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9}),
    )
    rows = [
        run(name, optimizer, options, initial_state, data, (mean, scale), device)
        for name, optimizer, options in settings
    ]
    write_csv(METRICS_PATH, tuple(rows[0]), rows)
    print(METRICS_PATH)
    with (CNN_RESULTS / "bandpower_validation_metrics.csv").open(newline="", encoding="utf-8") as source:
        comparison = list(csv.DictReader(source)) + rows
    print("Model,Macro F1,Balanced accuracy,Cohen's kappa")
    for row in comparison:
        print(",".join([row["model"], *(f"{float(row[field]):.6f}" for field in METRIC_FIELDS)]))


if __name__ == "__main__":
    main()
