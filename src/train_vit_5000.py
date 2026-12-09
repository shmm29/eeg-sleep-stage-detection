"""Train a frozen ViT linear head on the CNN's 5,000 training windows."""

import sys

import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_vit_spectrogram as vit
from src.paths import DATA_DIR, VIT_INTERMEDIATE, VIT_RESULTS
from models.vit_loader import HEAD, load_inference_model
from src.train_bandpower import ASSIGNMENTS, STAGES, selected_features

SELECTION = DATA_DIR / "selected_windows_5000.csv"
CACHE = VIT_INTERMEDIATE / "embeddings_5000.pt"
CHECKPOINT = VIT_INTERMEDIATE / "linear_head_5000.pt"
COMPARISON = VIT_RESULTS / "validation_comparison_900_vs_5000.csv"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def window_id(row):
    return row["participant_id"], row["recording_id"], float(row["start_seconds"])


def verify_cache(cache, expected, settings, backbone_hash):
    if cache["settings"] != settings or cache["backbone_sha256"] != backbone_hash:
        raise ValueError("Embedding cache preprocessing or backbone does not match.")
    for split, labels in expected.items():
        ids = cache["window_ids"][split]
        cached_labels = cache["labels"][split]
        vectors = cache["embeddings"][split]
        if (
            len(ids) != len(set(ids)) or len(ids) != len(cached_labels) or len(ids) != len(vectors)
            or dict(zip(ids, cached_labels)) != labels or not torch.isfinite(vectors).all()
        ):
            raise ValueError(f"Cached {split} embeddings do not match requested windows and stages.")


def build_cache(original, added_rows, settings, backbone, expected):
    if CACHE.is_file():
        cache = torch.load(CACHE, map_location="cpu", weights_only=True)
        try:
            verify_cache(cache, expected, settings, original["backbone_sha256"])
        except ValueError:
            print("Existing expanded cache did not match. Regenerating the added embeddings.", flush=True)
        else:
            print(f"Using verified expanded embedding cache {CACHE}.", flush=True)
            return cache

    # Only these additional training rows are passed to the EDF loader.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "added_training_windows.csv"
        vit.cnn.write_csv(path, tuple(added_rows[0]), added_rows)
        spectra, labels, ids = selected_features(
            path, vit.log_spectrogram, include_window_ids=True, splits=("train",),
        )
    added_labels = {window_id(row): row["stage"] for row in added_rows}
    if len(ids["train"]) != 4100 or dict(zip(ids["train"], labels["train"])) != added_labels:
        raise ValueError("Added EDF windows do not match the saved selection.")

    def progress(done, total):
        if done == total or done % 512 == 0:
            print(f"Extracted {done:,}/{total:,} added training embeddings.", flush=True)

    added, backbone_hash = vit.embed(
        backbone, {"train": np.stack(spectra["train"])}, settings, progress=progress,
    )
    if backbone_hash != original["backbone_sha256"]:
        raise RuntimeError("The frozen backbone does not match the original embedding cache.")

    merged_ids = original["window_ids"]["train"] + ids["train"]
    merged_labels = original["labels"]["train"] + labels["train"]
    merged_vectors = torch.cat((original["embeddings"]["train"], added["train"]))
    order = sorted(range(len(merged_ids)), key=lambda i: (merged_ids[i][1], merged_ids[i][2], merged_ids[i][0]))
    cache = {
        "settings": settings,
        "backbone_sha256": backbone_hash,
        "embeddings": {"train": merged_vectors[order], "validation": original["embeddings"]["validation"]},
        "window_ids": {"train": [merged_ids[i] for i in order], "validation": original["window_ids"]["validation"]},
        "labels": {"train": [merged_labels[i] for i in order], "validation": original["labels"]["validation"]},
    }
    verify_cache(cache, expected, settings, backbone_hash)
    temporary_cache = CACHE.with_suffix(".tmp")
    torch.save(cache, temporary_cache)
    temporary_cache.replace(CACHE)
    return cache


def metrics(count, checkpoint, actual, prediction, epoch):
    precision, recall, _, _ = precision_recall_fscore_support(
        actual, prediction, labels=vit.cnn.CLASS_IDS, zero_division=0,
    )
    n1, rem = STAGES.index("N1"), STAGES.index("REM")
    return {
        "training_windows": count,
        "validation_windows": len(actual),
        "best_epoch": epoch,
        "macro_f1": vit.cnn.macro_f1(actual, prediction),
        "overall_accuracy": accuracy_score(actual, prediction),
        "balanced_accuracy": vit.cnn.balanced_accuracy_score(actual, prediction),
        "n1_precision": precision[n1], "n1_recall": recall[n1],
        "n1_correct": sum(a == p == n1 for a, p in zip(actual, prediction)),
        "n1_predicted": prediction.count(n1),
        "rem_precision": precision[rem], "rem_recall": recall[rem],
        "rem_correct": sum(a == p == rem for a, p in zip(actual, prediction)),
        "rem_predicted": prediction.count(rem),
        "checkpoint": str(checkpoint),
    }


def main():
    VIT_INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    old_rows = read_rows(vit.SELECTION)
    new_rows = read_rows(SELECTION)
    if new_rows[:len(old_rows)] != old_rows:
        raise ValueError("The 5,000-window selection changed an original ViT window.")
    added_rows = new_rows[len(old_rows):]
    assignments = {row["participant_id"]: row["split"] for row in read_rows(ASSIGNMENTS)}
    if len(added_rows) != 4100 or any(assignments.get(row["participant_id"]) != "train"
                                     or row["split"] != "train" for row in added_rows):
        raise ValueError("Expected 4,100 additional windows from the saved training participants.")
    expected = {
        split: {window_id(row): row["stage"] for row in new_rows if row["split"] == split}
        for split in vit.SPLITS
    }
    if [len(expected[split]) for split in vit.SPLITS] != [5000, 150]:
        raise ValueError("Expected 5,000 unique training and 150 validation windows.")
    old_expected = {
        split: {window_id(row): row["stage"] for row in old_rows if row["split"] == split}
        for split in vit.SPLITS
    }
    backbone, _, saved_settings = load_inference_model()
    original = torch.load(vit.CACHE, map_location="cpu", weights_only=True)
    backbone_hash = vit.state_digest(backbone)
    if (
        saved_settings["selection_sha256"] != digest(vit.SELECTION)
        or saved_settings["assignments_sha256"] != digest(ASSIGNMENTS)
        or old_expected["validation"] != expected["validation"]
    ):
        raise ValueError("The original ViT selection, split assignments, or validation windows changed.")
    verify_cache(original, old_expected, saved_settings, backbone_hash)
    original_validation = vit.checked_validation_loader(original)
    print("Verified the original cache: 900 training and 150 validation embeddings.", flush=True)

    settings = {
        **saved_settings,
        "intensity_scaling_selection_sha256": saved_settings["selection_sha256"],
        "selection_sha256": digest(SELECTION),
    }
    cache = build_cache(original, added_rows, settings, backbone, expected)
    del backbone
    old_actual, old_predicted, old_epoch = vit.evaluate_head(
        HEAD, original_validation, original["embeddings"]["validation"].shape[1], original,
    )
    new_actual, new_predicted, new_epoch = vit.fit_head(cache, checkpoint=CHECKPOINT, learning_rate=0.001)
    if old_actual != new_actual:
        raise ValueError("The two heads were evaluated on different validation labels.")
    results = [
        metrics(900, HEAD, old_actual, old_predicted, old_epoch),
        metrics(5000, CHECKPOINT, new_actual, new_predicted, new_epoch),
    ]
    vit.cnn.write_csv(COMPARISON, tuple(results[0]), results)
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
