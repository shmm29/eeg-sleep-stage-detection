"""Evaluate the original epoch-45 frozen ViT head on the reserved test split."""

import csv
import hashlib
import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn

if __package__:
    from . import train_cnn_1d as cnn
    from . import train_vit_spectrogram as vit
    from .train_bandpower import SELECTED_WINDOWS
else:
    import train_cnn_1d as cnn
    import train_vit_spectrogram as vit
    from train_bandpower import SELECTED_WINDOWS

HEAD = vit.OUT / "linear_head.pt"
METRICS = vit.OUT / "final_test_metrics.csv"
STAGES = vit.OUT / "final_test_per_stage_metrics.csv"
MATRIX = vit.OUT / "final_test_confusion_matrix.png"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def verify_selection():
    participants = {"train": set(), "validation": set(), "test": set()}
    assignments = {row["participant_id"]: row["split"] for row in read_rows(vit.ASSIGNMENTS)}
    test = []
    for row in read_rows(vit.SELECTION):
        split = row["split"]
        participant = row["participant_id"]
        if assignments.get(participant) != split:
            raise ValueError(f"Participant {participant} disagrees with the saved assignment.")
        participants[split].add(participant)
        if split == "test":
            test.append(row)
    if participants["test"] & (participants["train"] | participants["validation"]):
        raise ValueError("A test participant appears in training or validation.")
    if participants["test"] != {p for p, split in assignments.items() if split == "test"}:
        raise ValueError("The test selection does not represent all saved test participants.")
    if len(participants["test"]) != 6 or len(test) != 150:
        raise ValueError("Expected 150 windows from six held-out participants.")
    if test != [row for row in read_rows(SELECTED_WINDOWS) if row["split"] == "test"]:
        raise ValueError("The expanded selection changed the originally reserved test rows.")
    keys = {
        (row["participant_id"], row["recording_id"], float(row["start_seconds"])): row["stage"]
        for row in test
    }
    if len(keys) != 150:
        raise ValueError("The reserved test rows include duplicate windows.")
    return keys, len(participants["test"])


def load_inference_model(head_path=HEAD, settings_path=vit.SETTINGS_PATH, weights_path=None):
    torch.set_num_threads(2)
    saved = torch.load(head_path, map_location="cpu", weights_only=True)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    original = next(
        row for row in read_rows(vit.OUT / "learning_rate_validation_comparison.csv")
        if float(row["rate_multiplier"]) == 1.0
    )
    if (
        saved["epoch"] != 45 or saved["stages"] != list(cnn.STAGES)
        or saved["training_loss"] != "unweighted cross-entropy"
        or saved.get("starting_learning_rate", 0.001) != 0.001
        or float(original["starting_learning_rate"]) != 0.001
        or int(original["best_epoch"]) != saved["epoch"]
        or saved["preprocessing"] != settings
        or saved["backbone_sha256"] == ""
    ):
        raise ValueError("The saved head or preprocessing does not match the original run.")

    backbone = vit.load_backbone(weights_path)
    if vit.state_digest(backbone) != saved["backbone_sha256"]:
        raise ValueError("The pretrained backbone does not match the saved head.")
    head = nn.Linear(backbone.hidden_dim, len(cnn.STAGES))
    head.load_state_dict(saved["head_state_dict"])
    head.requires_grad_(False).eval()
    return backbone, head, settings


def predict_spectrograms(model, spectra, progress=None):
    backbone, head, settings = model
    embeddings, _ = vit.embed(backbone, {"inference": np.stack(spectra)}, settings, progress=progress)
    with torch.inference_mode():
        return head(embeddings["inference"]).argmax(dim=1).tolist()


def main():
    expected, participant_count = verify_selection()
    model = load_inference_model()
    settings = model[2]
    if (
        settings["selection_sha256"] != hashlib.sha256(vit.SELECTION.read_bytes()).hexdigest()
        or settings["assignments_sha256"] != hashlib.sha256(vit.ASSIGNMENTS.read_bytes()).hexdigest()
    ):
        raise ValueError("The saved head and preprocessing do not match the final test selection.")
    features, labels, ids = vit.selected_features(
        vit.SELECTION, vit.log_spectrogram, include_window_ids=True, splits=("test",)
    )
    if len(ids["test"]) != 150 or dict(zip(ids["test"], labels["test"])) != expected:
        raise ValueError("Loaded test windows differ from the reserved selection.")
    print(f"Verified {len(expected)} reserved windows from {participant_count} held-out participants.", flush=True)
    predicted = predict_spectrograms(model, features["test"])
    actual = [cnn.STAGES.index(stage) for stage in labels["test"]]

    metrics = {
        "split": "final_test", "test_participants": participant_count, "test_windows": len(actual),
        "model": vit.MODEL, "weights": vit.WEIGHTS, "head_epoch": 45,
        "head_starting_learning_rate": 0.001, "accuracy": accuracy_score(actual, predicted),
        "macro_f1": cnn.macro_f1(actual, predicted),
        "balanced_accuracy": cnn.balanced_accuracy_score(actual, predicted),
        "cohen_kappa": cnn.cohen_kappa_score(actual, predicted, labels=cnn.CLASS_IDS),
    }
    precision, recall, _, support = precision_recall_fscore_support(
        actual, predicted, labels=cnn.CLASS_IDS, zero_division=0,
    )
    stage_rows = [
        {"stage": stage, "precision": p, "recall": r, "support": n}
        for stage, p, r, n in zip(cnn.STAGES, precision, recall, support)
    ]
    cnn.write_csv(METRICS, tuple(metrics), [metrics])
    cnn.write_csv(STAGES, tuple(stage_rows[0]), stage_rows)
    figure, ax = cnn.plt.subplots(figsize=(6, 5), layout="constrained")
    cnn.ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=cnn.CLASS_IDS, display_labels=cnn.STAGES,
        cmap="Blues", ax=ax,
    )
    ax.set_title("Frozen ViT-B/32 · Final test · 150 windows")
    figure.savefig(MATRIX, dpi=150)
    cnn.plt.close(figure)
    print(METRICS.read_text(), end="")
    print(STAGES.read_text(), end="")
    print(MATRIX)


if __name__ == "__main__":
    main()
