"""Create reproducible participant-level splits from the EEG window metadata."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import DATA_DIR

METADATA_PATH = DATA_DIR / "window_metadata.csv"
ASSIGNMENTS_PATH = DATA_DIR / "participant_splits.csv"
WINDOW_SPLITS_PATH = DATA_DIR / "window_metadata_with_splits.csv"
SEED = 42
SPLIT_SIZES = {"train": 18, "validation": 6, "test": 6}
STAGES = ("Wake", "N1", "N2", "N3", "REM")


def main():
    with METADATA_PATH.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        required = {"participant_id", "recording_id", "start_seconds", "stage"}
        if not required.issubset(fields) or "split" in fields:
            raise ValueError("Expected unsplit window metadata from check_recording.py.")
        windows = list(reader)

    participants = sorted({window["participant_id"] for window in windows})
    expected = sum(SPLIT_SIZES.values())
    if len(participants) != expected:
        raise ValueError(f"Expected {expected} participants, found {len(participants)}.")

    Random(SEED).shuffle(participants)
    assignments = {}
    offset = 0
    for split, size in SPLIT_SIZES.items():
        for participant in participants[offset : offset + size]:
            assignments[participant] = split
        offset += size

    participant_splits = defaultdict(set)
    recording_splits = defaultdict(set)
    recordings = defaultdict(set)
    counts = {split: Counter() for split in SPLIT_SIZES}
    for window in windows:
        participant = window["participant_id"]
        recording = window["recording_id"]
        stage = window["stage"]
        if not participant or not recording or stage not in STAGES:
            raise ValueError(f"Invalid window metadata: {window}")
        split = assignments[participant]
        window["split"] = split
        participant_splits[participant].add(split)
        recording_splits[recording].add(split)
        recordings[split].add(recording)
        counts[split][stage] += 1

    if any(len(splits) != 1 for splits in participant_splits.values()):
        raise ValueError("A participant appears in multiple splits.")
    if any(len(splits) != 1 for splits in recording_splits.values()):
        raise ValueError("A recording appears in multiple splits.")
    participant_counts = Counter(assignments.values())
    if participant_counts != SPLIT_SIZES:
        raise ValueError("Participant counts do not match the requested split sizes.")

    with ASSIGNMENTS_PATH.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["participant_id", "split"])
        writer.writerows(sorted(assignments.items()))
    with WINDOW_SPLITS_PATH.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=[*fields, "split"])
        writer.writeheader()
        writer.writerows(windows)

    print(f"Seed: {SEED}")
    print("Split,Participants,Recordings,Windows," + ",".join(STAGES))
    for split in SPLIT_SIZES:
        stage_counts = counts[split]
        row = [
            split,
            participant_counts[split],
            len(recordings[split]),
            sum(stage_counts.values()),
            *(stage_counts[stage] for stage in STAGES),
        ]
        print(",".join(map(str, row)))
    for split, stage_counts in counts.items():
        missing = [stage for stage in STAGES if not stage_counts[stage]]
        if missing:
            print(f"{split} missing stages: {', '.join(missing)}")
    if all(counts[split][stage] for split in SPLIT_SIZES for stage in STAGES):
        print("All five stages are present in every split.")
    print("Verified that every participant and recording belongs to exactly one split.")


if __name__ == "__main__":
    main()
