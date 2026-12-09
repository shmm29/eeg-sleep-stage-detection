"""Audit training artifacts and compare SGD training-window selections."""

from pathlib import Path
import sys

import argparse
import csv
from collections import Counter, defaultdict
from random import Random

import numpy as np
import torch
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_cnn_1d as cnn
from src.paths import DATA_DIR, CNN_INTERMEDIATE, CNN_RESULTS, EXPERIMENTS_DIR, INTERMEDIATE_MODELS
from data.check_recording import load_dataset
from data.select_windows import FIELDS, METADATA, proportional_quotas
from src.train_bandpower import ASSIGNMENTS

OUT = EXPERIMENTS_DIR / "cnn_sampling"
SELECTIONS = DATA_DIR / "cnn_sampling"
SEED = 42
FLAT_RANGE_UV = 1
FLAT_SECONDS = 2
SPIKE_PEAK_UV = 180
SPIKE_STEP_UV = 280


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def key(row):
    return row["recording_id"], float(row["start_seconds"])


def training_pool():
    train_ids = {row["participant_id"] for row in read_rows(ASSIGNMENTS) if row["split"] == "train"}
    assert len(train_ids) == 18
    pool = [row for row in read_rows(METADATA) if row["participant_id"] in train_ids]
    assert len({key(row) for row in pool}) == len(pool)
    return pool


def audit(pool, balanced):
    grouped = defaultdict(dict)
    for row in pool:
        recording, seconds = key(row)
        grouped[recording][round(seconds * cnn.SAMPLE_RATE)] = row
    balanced_keys = {key(row) for row in balanced}
    flags, metrics = [], []
    examples = defaultdict(list)
    for participant, recording, raw, windows in load_dataset(recording_ids=grouped):
        assert raw.info["sfreq"] == cnn.SAMPLE_RATE
        eeg_uv, = raw.get_data()
        eeg_uv *= 1e6
        for window in windows:
            row = grouped[recording].pop(window.start_sample)
            assert row["participant_id"] == participant and row["stage"] == window.stage
            signal = eeg_uv[window.start_sample:window.stop_sample]
            assert signal.shape == (cnn.WINDOW_SAMPLES,) and np.isfinite(signal).all()
            blocks = signal.reshape(-1, FLAT_SECONDS * cnn.SAMPLE_RATE)
            ranges = np.ptp(blocks, axis=1)
            block = int(ranges.argmin())
            flat_range = float(ranges[block])
            differences = np.abs(np.diff(signal))
            centered = np.abs(signal - np.median(signal))
            peak = float(centered.max())
            step = float(differences.max())
            # Require a rapid step at the large excursion itself.
            spike_steps = np.where(np.maximum(centered[1:], centered[:-1]) >= SPIKE_PEAK_UV, differences, 0)
            spike_index = int(spike_steps.argmax())
            spike = spike_steps[spike_index] >= SPIKE_STEP_UV
            flat = flat_range <= FLAT_RANGE_UV
            metrics.append((flat_range, peak, step))
            in_balanced = key(row) in balanced_keys
            if flat or spike:
                flags.append({**row, "flat": int(flat), "spike": int(spike), "in_balanced": int(in_balanced)})
            for rule, flagged, score, focus in (
                ("flat", flat, -flat_range, block * FLAT_SECONDS + FLAT_SECONDS / 2),
                ("spike", spike, float(spike_steps[spike_index]), spike_index / cnn.SAMPLE_RATE),
            ):
                if flagged or rule == "flat":
                    candidates = examples[rule]
                    rank = (flagged, in_balanced, score) if rule == "spike" else (flagged, score)
                    # Keep one representative per recording and four overall.
                    existing = next((item for item in candidates if item[1]["recording_id"] == recording), None)
                    if existing is not None:
                        if rank <= existing[0]:
                            continue
                        candidates.remove(existing)
                    candidates.append((rank, row, signal.copy(), focus))
                    candidates.sort(key=lambda item: item[0], reverse=True)
                    del candidates[4:]

    assert not any(grouped.values()), "Some training windows were not inspected."
    fields = (*FIELDS[:-1], "flat", "spike", "in_balanced")
    cnn.write_csv(OUT / "artifact_flags.csv", fields, flags)
    summary = []
    for name, population in (("training_pool", pool), ("balanced_selection", balanced)):
        counts = Counter(row["stage"] for row in population)
        for stage in cnn.STAGES:
            hits = [row for row in flags if row["stage"] == stage and (name == "training_pool" or row["in_balanced"])]
            summary.append({
                "population": name, "stage": stage, "windows": counts[stage],
                "flat": sum(row["flat"] for row in hits),
                "spike": sum(row["spike"] for row in hits),
                "both": sum(row["flat"] and row["spike"] for row in hits),
                "either": len(hits),
            })
    cnn.write_csv(OUT / "artifact_counts.csv", tuple(summary[0]), summary)
    quantiles = np.percentile(metrics, [1, 50, 95, 99, 99.9, 100], axis=0)
    names = ("percentile", "minimum_2s_range_uv", "median_centered_peak_uv", "max_sample_step_uv")
    cnn.write_csv(OUT / "training_amplitude_quantiles.csv", names, [
        dict(zip(names, (percentile, *values)))
        for percentile, values in zip((1, 50, 95, 99, 99.9, 100), quantiles)
    ])
    for rule, candidates in examples.items():
        figure, axes = cnn.plt.subplots(len(candidates), 2, squeeze=False, figsize=(12, 2.6 * len(candidates)), layout="constrained")
        time = np.arange(cnn.WINDOW_SAMPLES) / cnn.SAMPLE_RATE
        for (_, row, signal, focus), (full, zoom) in zip(candidates, axes):
            full.plot(time, signal, linewidth=0.65)
            full.axvline(focus, color="tab:red", alpha=0.6)
            full.set(title=f"{row['recording_id']} at {row['start_seconds']} s, {row['stage']}", ylabel="EEG (µV)")
            nearby = np.abs(time - focus) <= (1.5 if rule == "flat" else 0.3)
            zoom.plot(time[nearby], signal[nearby], linewidth=0.8)
            zoom.set(xlabel="Seconds within window", ylabel="EEG (µV)")
        figure.savefig(OUT / f"artifact_{rule}_examples.png", dpi=150)
        cnn.plt.close(figure)
    print(f"Inspected {len(pool)} training windows, flagged {len(flags)}.")
    print((OUT / "artifact_counts.csv").read_text(), flush=True)


def selections(pool, balanced, validation, clean):
    rng = Random(SEED)
    stage_rows = defaultdict(list)
    for row in pool:
        stage_rows[row["stage"]].append(row)
    quotas = proportional_quotas(stage_rows, 450)
    proportional = [
        {**row, "split": "train"}
        for stage in cnn.STAGES
        for row in rng.sample(stage_rows[stage], quotas[stage])
    ]
    conditions = {"proportional": proportional, "balanced": balanced}
    if clean:
        flags = {key(row) for row in read_rows(OUT / "artifact_flags.csv")}
        used = {key(row) for row in balanced} | flags
        cleaned = []
        replacements = []
        for row in balanced:
            if key(row) not in flags:
                cleaned.append(row)
                continue
            available = [candidate for candidate in stage_rows[row["stage"]] if key(candidate) not in used]
            same_participant = [candidate for candidate in available if candidate["participant_id"] == row["participant_id"]]
            replacement = rng.choice(same_participant or available)
            cleaned.append({**replacement, "split": "train"})
            used.add(key(replacement))
            replacements.append({
                "stage": row["stage"],
                **{f"removed_{field}": row[field] for field in FIELDS[:3]},
                **{f"replacement_{field}": replacement[field] for field in FIELDS[:3]},
            })
        if not replacements:
            raise ValueError("No flagged balanced training windows to replace.")
        cnn.write_csv(OUT / "artifact_replacements.csv", tuple(replacements[0]), replacements)
        print(f"Replaced {len(replacements)} windows in the balanced selection.", flush=True)
        conditions["balanced_cleaned"] = cleaned

    for name, windows in conditions.items():
        assert len({key(row) for row in windows}) == len(windows) == 450
        if name != "proportional":
            assert Counter(row["stage"] for row in windows) == dict.fromkeys(cnn.STAGES, 90)
        cnn.write_csv(SELECTIONS / f"{name}_selection.csv", FIELDS, windows + validation)
        print(f"{name} training counts: {dict(Counter(row['stage'] for row in windows))}", flush=True)
    return conditions


def evaluate(name, checkpoint_path, data, scaling, device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert tuple(saved["stages"]) == cnn.STAGES and saved["seed"] == cnn.SEED
    assert saved["optimizer"] == "SGD" and saved["device"] == str(device)
    assert (saved["input_mean"], saved["input_std"]) == scaling
    model = cnn.SleepCNN().to(device)
    model.load_state_dict(saved["model_state_dict"])
    loader = DataLoader(data["validation"], batch_size=cnn.BATCH_SIZE, shuffle=False)
    loss, actual, predicted = cnn.pass_batches(model, loader, cnn.nn.CrossEntropyLoss(), device)
    assert loss == saved["validation_loss"]
    results = {
        "condition": name,
        "validation_windows": len(actual),
        "best_epoch": saved["epoch"],
        "macro_f1": cnn.macro_f1(actual, predicted),
        "balanced_accuracy": cnn.balanced_accuracy_score(actual, predicted),
        "cohen_kappa": cnn.cohen_kappa_score(actual, predicted, labels=cnn.CLASS_IDS),
    }
    for index, stage in enumerate(cnn.STAGES):
        total = actual.count(index)
        correct = sum(a == p == index for a, p in zip(actual, predicted))
        results[f"recall_{stage}"] = correct / total
        if stage == "REM":
            assert total == 10
            results["REM_correct_out_of_10"] = f"{correct}/{total}"
    results["checkpoint"] = str(checkpoint_path)
    return results


def compare(pool, balanced, validation, clean):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    cnn.seed_all()
    initial = cnn.SleepCNN().state_dict()
    conditions = selections(pool, balanced, validation, clean)
    original = CNN_INTERMEDIATE / "cnn_1d_sgd.pt"
    original_log = read_rows(CNN_RESULTS / "cnn_1d_sgd_epochs.csv")
    rerun = torch.load(CNN_INTERMEDIATE / "cnn_1d_sgd_lr_0.01.pt", map_location="cpu", weights_only=True)
    saved = torch.load(original, map_location="cpu", weights_only=True)
    assert float(original_log[0]["learning_rate"]) == rerun["starting_learning_rate"] == 0.01
    assert original_log == read_rows(CNN_RESULTS / "cnn_1d_sgd_lr_0.01_epochs.csv")
    assert all(torch.equal(value, rerun["model_state_dict"][key])
               for key, value in saved["model_state_dict"].items())
    assert int(min(original_log, key=lambda row: float(row["validation_loss"]))["epoch"]) == saved["epoch"]
    rows = []
    for name in conditions:
        prefix = INTERMEDIATE_MODELS / "cnn_sampling" / name
        data, mean, scale = cnn.datasets(SELECTIONS / f"{name}_selection.csv")
        assert len(data["train"]) == 450 and len(data["validation"]) == 150
        if name == "balanced":
            checkpoint = original
        else:
            cnn.run("SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9},
                    initial, data, (mean, scale), device, output_prefix=prefix, results_dir=OUT)
            checkpoint = prefix.with_suffix(".pt")
        result = evaluate(name, checkpoint, data, (mean, scale), device)
        if name == "balanced":
            baseline = next(row for row in read_rows(cnn.METRICS_PATH) if row["optimizer"] == "SGD")
            assert all(result[field] == float(baseline[field]) for field in cnn.METRIC_FIELDS)
        rows.append(result)
    path = OUT / "validation_comparison.csv"
    cnn.write_csv(path, tuple(rows[0]), rows)
    print(path)
    print(path.read_text(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "compare"))
    parser.add_argument("--clean", action="store_true", help="Include cleaning after reviewing flagged waveforms.")
    options = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    SELECTIONS.mkdir(exist_ok=True)
    selected = read_rows(cnn.SELECTED_WINDOWS)
    balanced = [row for row in selected if row["split"] == "train"]
    validation = [row for row in selected if row["split"] == "validation"]
    pool = training_pool()
    if options.phase == "audit":
        audit(pool, balanced)
    else:
        compare(pool, balanced, validation, options.clean)


if __name__ == "__main__":
    main()
