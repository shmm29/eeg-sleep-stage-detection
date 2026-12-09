"""Isolate the effect of REM loss weighting on the 900-window SGD CNN."""

from pathlib import Path
import sys

import argparse
import math

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_cnn_1d as cnn
from src.paths import CNN_INTERMEDIATE, CNN_RESULTS
from src.train_cnn_expanded import PREFIX as UNWEIGHTED_PREFIX, SELECTION

PREFIX = CNN_INTERMEDIATE / "cnn_1d_balanced_900_rem_weighted_sgd"
COMPARISON = CNN_RESULTS / "cnn_1d_balanced_900_rem_weight_comparison.csv"
SWEEP_COMPARISON = CNN_RESULTS / "cnn_1d_balanced_900_rem_weight_sweep.csv"


def evaluate(name, path, loader, device, *, include_false_positives=False):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = cnn.SleepCNN().to(device)
    model.load_state_dict(saved["model_state_dict"])
    loss, actual, predicted = cnn.pass_batches(model, loader, cnn.nn.CrossEntropyLoss(), device)
    if abs(loss - saved["validation_loss"]) > 1e-6:
        raise ValueError(f"Validation loss did not reproduce for {path}.")
    rem = cnn.STAGES.index("REM")
    metrics = {
        "model": name,
        "best_epoch": saved["epoch"],
        "rem_recall_percent": 100 * recall_score(actual, predicted, labels=[rem], average="macro", zero_division=0),
        "rem_precision": precision_score(actual, predicted, labels=[rem], average="macro", zero_division=0),
        "macro_f1": cnn.macro_f1(actual, predicted),
        "balanced_accuracy": cnn.balanced_accuracy_score(actual, predicted),
        "overall_accuracy": accuracy_score(actual, predicted),
        "unweighted_validation_loss": loss,
        "checkpoint": str(path),
    }
    if include_false_positives:
        metrics["non_rem_predicted_rem"] = sum(a != rem and p == rem for a, p in zip(actual, predicted))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rem-weights", nargs="+", type=float, metavar="WEIGHT",
                        help="Train new REM weights and compare with the saved 1.0 and 1.5 checkpoints.")
    rates = parser.parse_args().rem_weights
    if rates and (len(set(rates)) != len(rates) or any(
        not math.isfinite(rate) or rate <= 0 or rate in (1.0, 1.5) for rate in rates
    )):
        parser.error("new REM weights must be distinct, positive, finite, and different from 1.0 and 1.5")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    original_path = UNWEIGHTED_PREFIX.with_suffix(".pt")
    original = torch.load(original_path, map_location="cpu", weights_only=True)
    if tuple(original["stages"]) != cnn.STAGES or original["seed"] != cnn.SEED:
        raise ValueError("Original model class order or seed differs from the current CNN.")
    weights_by_stage = {"Wake": 1.0, "N1": 1.0, "N2": 1.0, "N3": 1.0, "REM": 1.5}
    weights = torch.tensor([weights_by_stage[stage] for stage in cnn.STAGES], dtype=torch.float32)
    if cnn.STAGES != ("Wake", "N1", "N2", "N3", "REM") or weights.tolist() != [1, 1, 1, 1, 1.5]:
        raise ValueError("Unexpected loss weight or class order.")
    print(f"Class order and weights: {list(zip(cnn.STAGES, weights.tolist()))}", flush=True)

    device = torch.device(original["device"])
    data, mean, scale = cnn.datasets(SELECTION)
    if len(data["train"]) != 900 or len(data["validation"]) != 150:
        raise ValueError("Expected the original expanded selection sizes.")
    if (mean, scale) != (original["input_mean"], original["input_std"]):
        raise ValueError("Preprocessing statistics differ from the unweighted run.")

    loader = DataLoader(data["validation"], batch_size=cnn.BATCH_SIZE, shuffle=False)
    if rates:
        cnn.seed_all()
        initial = cnn.SleepCNN().state_dict()
        checkpoints = {1.0: original_path, 1.5: PREFIX.with_suffix(".pt")}
        for rate in rates:
            prefix = CNN_INTERMEDIATE / f"cnn_1d_balanced_900_rem_weight_{str(rate).replace('.', 'p')}_sgd"
            stage_weights = torch.tensor(
                [rate if stage == "REM" else 1.0 for stage in cnn.STAGES], dtype=torch.float32
            )
            print(f"Class order and weights: {list(zip(cnn.STAGES, stage_weights.tolist()))}", flush=True)
            cnn.run(
                "SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
                initial, data, (mean, scale), device, output_prefix=prefix, class_weights=stage_weights,
            )
            checkpoints[rate] = prefix.with_suffix(".pt")
        results = [
            {"rem_weight": rate, **evaluate(
                f"REM weight {rate:g}", path, loader, device, include_false_positives=True,
            )}
            for rate, path in sorted(checkpoints.items())
        ]
        cnn.write_csv(SWEEP_COMPARISON, tuple(results[0]), results)
        print(SWEEP_COMPARISON)
        print(SWEEP_COMPARISON.read_text(), end="")
        return

    baseline = evaluate("Unweighted", original_path, loader, device)
    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    cnn.run(
        "SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
        initial, data, (mean, scale), device, output_prefix=PREFIX, class_weights=weights,
    )
    weighted = evaluate("REM weighted (1.5)", PREFIX.with_suffix(".pt"), loader, device)
    cnn.write_csv(COMPARISON, tuple(baseline), (baseline, weighted))
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
