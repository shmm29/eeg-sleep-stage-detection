"""Add balanced training windows and compare against the original SGD CNN."""

from collections import Counter, defaultdict
from random import Random

import numpy as np
import torch

if __package__:
    from . import train_cnn_1d as cnn
    from .select_windows import FIELDS, METADATA
    from .train_bandpower import ASSIGNMENTS, selected_features
    from .train_cnn_full import BASELINE, evaluate, rows
else:
    import train_cnn_1d as cnn
    from select_windows import FIELDS, METADATA
    from train_bandpower import ASSIGNMENTS, selected_features
    from train_cnn_full import BASELINE, evaluate, rows

SEED = 42
ADDITIONS_PER_STAGE = 90
SELECTION = cnn.ROOT / "selected_windows_900.csv"
PREFIX = cnn.ROOT / "cnn_1d_balanced_900_sgd"
COMPARISON = cnn.ROOT / "cnn_1d_balanced_900_comparison.csv"


def window_key(row):
    return row["recording_id"], float(row["start_seconds"])


def expand_selection():
    assignments = {row["participant_id"]: row["split"] for row in rows(ASSIGNMENTS)}
    train_ids = {participant for participant, split in assignments.items() if split == "train"}
    original = rows(cnn.SELECTED_WINDOWS)
    original_train = [row for row in original if row["split"] == "train"]
    existing = {window_key(row) for row in original}
    if (
        len(train_ids) != 18
        or {row["participant_id"] for row in original_train} != train_ids
        or len(existing) != len(original)
        or Counter(row["stage"] for row in original_train) != dict.fromkeys(cnn.STAGES, 90)
        or any(assignments[row["participant_id"]] != row["split"] for row in original)
    ):
        raise ValueError("The original selection or participant assignments do not match the experiment.")

    pools = {stage: defaultdict(list) for stage in cnn.STAGES}
    for row in rows(METADATA):
        if row["participant_id"] in train_ids and window_key(row) not in existing:
            pools[row["stage"]][row["participant_id"]].append({**row, "split": "train"})

    rng = Random(SEED)
    additions = []
    for stage in cnn.STAGES:
        by_participant = pools[stage]
        for participant in sorted(by_participant):
            rng.shuffle(by_participant[participant])
        remaining = ADDITIONS_PER_STAGE
        while remaining:
            eligible = sorted(participant for participant, pool in by_participant.items() if pool)
            if not eligible:
                raise ValueError(f"Insufficient unique additional windows for {stage}.")
            rng.shuffle(eligible)
            for participant in eligible[:remaining]:
                additions.append(by_participant[participant].pop())
            remaining -= min(remaining, len(eligible))

    expanded = original + additions
    if len({window_key(row) for row in expanded}) != len(expanded):
        raise ValueError("The expanded selection contains duplicate windows.")
    cnn.write_csv(SELECTION, FIELDS, expanded)
    if rows(SELECTION)[:len(original)] != original:
        raise ValueError("The expanded selection changed original rows.")
    print(f"Added windows by stage: {dict(Counter(row['stage'] for row in additions))}", flush=True)
    print(f"Added windows by participant: {dict(sorted(Counter(row['participant_id'] for row in additions).items()))}", flush=True)


def main():
    expand_selection()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device(torch.load(BASELINE, map_location="cpu", weights_only=True)["device"])
    data, mean, scale = cnn.datasets(SELECTION)
    if len(data["train"]) != 900 or len(data["validation"]) != 150:
        raise ValueError("Expected 900 training windows and the original 150 validation windows.")
    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    cnn.run(
        "SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
        initial, data, (mean, scale), device, output_prefix=PREFIX,
    )

    signals, labels = selected_features(SELECTION, transform=cnn.waveform)
    validation = np.asarray(signals["validation"])
    targets = np.asarray([cnn.STAGES.index(stage) for stage in labels["validation"]], dtype=np.int64)
    results = []
    for path, count in ((BASELINE, 450), (PREFIX.with_suffix(".pt"), 900)):
        result = evaluate(path, f"Balanced SGD ({count} windows)", validation, targets, device)
        result.pop("cohen_kappa")
        result["REM_correct_out_of_10"] = f"{round(result['recall_REM'] * 10)}/10"
        if labels["validation"].count("REM") != 10:
            raise ValueError("Expected ten REM windows in the original validation set.")
        results.append(result)
    cnn.write_csv(COMPARISON, tuple(results[0]), results)
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
