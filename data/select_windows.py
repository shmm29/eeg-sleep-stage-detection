"""Select a reproducible subset of scored windows within saved participant splits."""

from pathlib import Path
import sys

import csv
from collections import Counter, defaultdict
from random import Random

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import DATA_DIR
from src.train_bandpower import ASSIGNMENTS, SELECTED_WINDOWS, STAGES

METADATA = DATA_DIR / "window_metadata.csv"
SEED = 42
SPLIT_SIZES = {"train": 450, "validation": 150, "test": 150}
PARTICIPANT_COUNTS = {"train": 18, "validation": 6, "test": 6}
FIELDS = ("participant_id", "recording_id", "start_seconds", "stage", "split")
MIN_STAGE = 10


def proportional_quotas(stage_rows, size):
    """Apportion slots proportionally, reserving the minimum for rare stages."""
    counts = {stage: len(stage_rows[stage]) for stage in STAGES}
    if min(counts.values()) < MIN_STAGE or sum(counts.values()) < size:
        raise ValueError("Too few windows to meet the split size and stage minimum.")
    quotas = {}
    remaining = list(STAGES)
    while remaining:
        slots = size - sum(quotas.values())
        population = sum(counts[stage] for stage in remaining)
        rare = [stage for stage in remaining if slots * counts[stage] < MIN_STAGE * population]
        if not rare:
            for stage in remaining:
                quotas[stage] = slots * counts[stage] // population
            order = sorted(
                remaining, key=lambda stage: (slots * counts[stage]) % population, reverse=True
            )
            for stage in order[: size - sum(quotas.values())]:
                quotas[stage] += 1
            return quotas
        for stage in rare:
            quotas[stage] = MIN_STAGE
            remaining.remove(stage)
    return quotas


def select_split(stage_rows, split, participants, rng):
    if split == "train":
        quotas = dict.fromkeys(STAGES, SPLIT_SIZES[split] // len(STAGES))
    else:
        quotas = proportional_quotas(stage_rows, SPLIT_SIZES[split])
    if any(len(stage_rows[stage]) < count for stage, count in quotas.items()):
        raise ValueError(f"Too few {split} windows to meet stage quotas.")

    pools = {stage: defaultdict(list) for stage in STAGES}
    for stage in STAGES:
        for row in stage_rows[stage]:
            pools[stage][row["participant_id"]].append(row)
        for rows in pools[stage].values():
            rng.shuffle(rows)

    # Reserve one window per participant before filling the stage quotas.
    selected = []
    for participant in sorted(participants):
        available = [stage for stage in STAGES if quotas[stage] and pools[stage].get(participant)]
        if not available:
            raise ValueError(f"No eligible {split} window for {participant}.")
        stage = rng.choices(available, weights=[len(pools[s][participant]) for s in available])[0]
        selected.append(pools[stage][participant].pop())
        quotas[stage] -= 1

    for stage, count in quotas.items():
        pool = pools[stage]
        if split == "train":
            # Give each participant with available windows one turn per round.
            while count:
                eligible = [participant for participant, rows in sorted(pool.items()) if rows]
                rng.shuffle(eligible)
                for participant in eligible[:count]:
                    selected.append(pool[participant].pop())
                count -= min(count, len(eligible))
        else:
            selected.extend(rng.sample([row for rows in pool.values() for row in rows], count))
    return selected


def main():
    with ASSIGNMENTS.open(newline="", encoding="utf-8") as source:
        assignments = {}
        for row in csv.DictReader(source):
            participant, split = row["participant_id"], row["split"]
            if not participant or participant in assignments or split not in SPLIT_SIZES:
                raise ValueError(f"Invalid saved assignment for {participant!r}.")
            assignments[participant] = split
    if Counter(assignments.values()) != PARTICIPANT_COUNTS:
        raise ValueError("Saved assignments must contain 18 train, 6 validation, and 6 test participants.")

    grouped = {split: defaultdict(list) for split in SPLIT_SIZES}
    seen = set()
    with METADATA.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            participant = row["participant_id"]
            key = row["recording_id"], float(row["start_seconds"])
            if key in seen or row["stage"] not in STAGES or participant not in assignments:
                raise ValueError(f"Invalid or duplicate source window: {row}")
            seen.add(key)
            row["split"] = assignments[participant]
            grouped[row["split"]][row["stage"]].append(row)

    rng = Random(SEED)
    selection = []
    print("Split,Windows," + ",".join(STAGES))
    for split, size in SPLIT_SIZES.items():
        participants = {participant for participant, label in assignments.items() if label == split}
        rows = select_split(grouped[split], split, participants, rng)
        by_participant = Counter(row["participant_id"] for row in rows)
        by_stage = Counter(row["stage"] for row in rows)
        keys = {(row["recording_id"], float(row["start_seconds"])) for row in rows}
        if len(rows) != size or len(keys) != size or set(by_participant) != participants:
            raise ValueError(f"Selection failed size, uniqueness, or participant coverage for {split}.")
        if any(by_stage[stage] < MIN_STAGE for stage in STAGES):
            raise ValueError(f"Selection failed stage coverage for {split}.")
        selection.extend(rows)
        print(",".join(map(str, (split, size, *(by_stage[stage] for stage in STAGES)))))
        print("  " + ", ".join(f"{participant}={by_participant[participant]}" for participant in sorted(participants)))

    with SELECTED_WINDOWS.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(selection)
    print(SELECTED_WINDOWS)


if __name__ == "__main__":
    main()
