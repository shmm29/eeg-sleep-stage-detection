"""Expand the 3,000-window selection and evaluate the two saved CNNs."""

from pathlib import Path
import sys

from collections import Counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import CNN_RESULTS, DATA_DIR, MODELS_DIR
from src import train_cnn_1d as cnn
from src import train_cnn_1500_batch16 as selection_tools
from src import train_cnn_3000_batch16 as previous

SELECTION = DATA_DIR / "selected_windows_5000.csv"
PREFIX = MODELS_DIR / "cnn_1d_5000_batch_16"
COMPARISON = CNN_RESULTS / "cnn_1d_5000_vs_3000_batch16_validation_comparison.csv"


def main():
    selection_tools.expand_selection(
        previous.SELECTION, SELECTION, original_per_stage=600, additions_per_stage=400,
    )
    train = [row for row in selection_tools.rows(SELECTION) if row["split"] == "train"]
    if (
        len(train) != 5000
        or len({selection_tools.window_key(row) for row in train}) != 5000
        or Counter(row["stage"] for row in train) != dict.fromkeys(cnn.STAGES, 1000)
        or len({row["participant_id"] for row in train}) != 18
    ):
        raise ValueError("Expected 5,000 unique training windows, 1,000 per stage, from 18 participants.")
    print(f"Verified 5,000 unique training rows (1,000 per stage): {SELECTION}", flush=True)

    prior_path = previous.PREFIX.with_suffix(".pt")
    balanced = selection_tools.read_waveforms(selection_tools.BALANCED_VALIDATION, "validation", 500)
    device = previous.train_batch16(SELECTION, 5000, prior_path, PREFIX, balanced)
    validation = {
        "original_150": selection_tools.read_waveforms(selection_tools.ORIGINAL_SELECTION, "validation", 150),
    }
    comparison = previous.compare_checkpoints(
        ((3000, prior_path), (5000, PREFIX.with_suffix(".pt"))), validation, device,
    )
    cnn.write_csv(COMPARISON, tuple(comparison[0]), comparison)
    print(COMPARISON)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
