"""Fit an original-settings ViT head on 1,500 verified cached EEG embeddings."""

from pathlib import Path
import sys

from collections import Counter
import json

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_vit_spectrogram as vit
from src import train_vit_5000 as expanded
from src.paths import DATA_DIR, VIT_INTERMEDIATE, VIT_RESULTS
from models.vit_loader import HEAD
from src.train_bandpower import ASSIGNMENTS, STAGES

SELECTION = DATA_DIR / "selected_windows_1500.csv"
CHECKPOINT = VIT_INTERMEDIATE / "linear_head_1500.pt"
COMPARISON = VIT_RESULTS / "validation_comparison_900_vs_1500_vs_5000.csv"


def expected_windows(path, train_count, assignments):
    result = {split: {} for split in vit.SPLITS}
    for row in expanded.read_rows(path):
        split = row["split"]
        if split not in result:
            continue
        uid = expanded.window_id(row)
        if uid in result[split] or assignments[uid[0]] != split:
            raise ValueError(f"Duplicate window or conflicting split: {uid}.")
        result[split][uid] = row["stage"]
    if len(result["train"]) != train_count or len(result["validation"]) != 150:
        raise ValueError(f"Unexpected train or validation size in {path}.")
    return result


def main():
    VIT_INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    saved_settings = json.loads(vit.SETTINGS_PATH.read_text(encoding="utf-8"))
    if (
        saved_settings["selection_sha256"] != expanded.digest(vit.SELECTION)
        or saved_settings["assignments_sha256"] != expanded.digest(ASSIGNMENTS)
    ):
        raise ValueError("Original ViT selection or participant assignments changed.")
    assignments = {row["participant_id"]: row["split"] for row in expanded.read_rows(ASSIGNMENTS)}
    original_expected = expected_windows(vit.SELECTION, 900, assignments)
    subset_expected = expected_windows(SELECTION, 1500, assignments)
    expanded_expected = expected_windows(expanded.SELECTION, 5000, assignments)
    if (
        original_expected["validation"] != subset_expected["validation"]
        or original_expected["validation"] != expanded_expected["validation"]
        or Counter(subset_expected["train"].values()) != dict.fromkeys(STAGES, 300)
        or any(expanded_expected["train"].get(uid) != stage for uid, stage in subset_expected["train"].items())
    ):
        raise ValueError("The 1,500-window selection is not a balanced subset with unchanged validation.")
    original = torch.load(vit.CACHE, map_location="cpu", weights_only=True)
    full = torch.load(expanded.CACHE, map_location="cpu", weights_only=True)
    backbone_hash = torch.load(HEAD, map_location="cpu", weights_only=True)["backbone_sha256"]
    frozen_settings = {
        **saved_settings,
        "intensity_scaling_selection_sha256": saved_settings["selection_sha256"],
    }
    expanded.verify_cache(original, original_expected, saved_settings, backbone_hash)
    expanded.verify_cache(
        full, expanded_expected, {**frozen_settings, "selection_sha256": expanded.digest(expanded.SELECTION)},
        backbone_hash,
    )
    if (
        original["window_ids"]["validation"] != full["window_ids"]["validation"]
        or not torch.equal(original["embeddings"]["validation"], full["embeddings"]["validation"])
    ):
        raise ValueError("Original and expanded caches contain different validation embeddings.")
    positions = [i for i, uid in enumerate(full["window_ids"]["train"]) if uid in subset_expected["train"]]
    subset = {
        "settings": {**frozen_settings, "selection_sha256": expanded.digest(SELECTION)},
        "backbone_sha256": backbone_hash,
        "embeddings": {**full["embeddings"], "train": full["embeddings"]["train"][positions]},
        "labels": {**full["labels"], "train": [full["labels"]["train"][i] for i in positions]},
        "window_ids": {**full["window_ids"], "train": [full["window_ids"]["train"][i] for i in positions]},
    }
    expanded.verify_cache(subset, subset_expected, subset["settings"], backbone_hash)
    print("Verified 1,500 training IDs and reused exact embeddings from the 5,000-window cache.", flush=True)

    validation = vit.checked_validation_loader(original)
    width = original["embeddings"]["validation"].shape[1]
    expected_targets = validation.dataset.tensors[1].tolist()
    actual, prediction, epoch = vit.fit_head(subset, checkpoint=CHECKPOINT, learning_rate=0.001)
    if actual != expected_targets:
        raise ValueError("The new head was evaluated on different validation labels.")
    comparisons = [expanded.metrics(1500, CHECKPOINT, actual, prediction, epoch)]
    for count, path, cache in ((900, HEAD, original), (5000, expanded.CHECKPOINT, full)):
        actual, prediction, epoch = vit.evaluate_head(path, validation, width, cache)
        comparisons.append(expanded.metrics(count, path, actual, prediction, epoch))
    comparisons.sort(key=lambda row: row["training_windows"])
    vit.cnn.write_csv(COMPARISON, tuple(comparisons[0]), comparisons)
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
