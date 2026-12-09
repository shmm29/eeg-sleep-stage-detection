"""Index Sleep-EDF windows, summarize recordings, and plot an example."""

import csv
import math
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib
import mne

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import CNN_RESULTS, DATA_DIR

RAW_DIR = DATA_DIR / "raw"
PLOT_PATH = CNN_RESULTS / "recording_window.png"
WINDOWS_PATH = DATA_DIR / "window_metadata.csv"
SUMMARY_PATH = DATA_DIR / "recording_summary.csv"
CHANNEL = "EEG Fpz-Cz"
WINDOW_SECONDS = 30
STAGE_LABELS = {
    "Sleep stage W": "Wake",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}


@dataclass(frozen=True)
class Window:
    start_sample: int
    stop_sample: int
    onset: float
    end: float
    stage: str
    description: str


def recording_pairs(raw_dir):
    """Yield participant ID, recording ID, PSG path, and hypnogram path."""
    hypnograms = {}
    for path in sorted(raw_dir.rglob("*-Hypnogram.edf")):
        key = path.name.removesuffix("-Hypnogram.edf")[:-1]
        if key in hypnograms:
            raise ValueError(f"Multiple hypnograms for {key}.")
        hypnograms[key] = path

    seen = set()
    for psg in sorted(raw_dir.rglob("*-PSG.edf")):
        recording_id = psg.name.removesuffix("-PSG.edf")
        # Sleep-EDF encodes the participant in the first five characters
        # and the scorer in the final character of the hypnogram stem.
        key = recording_id[:-1]
        if key in seen:
            raise ValueError(f"Multiple PSGs for {key}.")
        seen.add(key)
        hypnogram = hypnograms.pop(key, None)
        if hypnogram is None:
            warnings.warn(f"No matching hypnogram for {psg.name}.")
            continue
        yield recording_id[:5], recording_id, psg, hypnogram

    for hypnogram in hypnograms.values():
        warnings.warn(f"No matching PSG for {hypnogram.name}.")


def load_dataset(raw_dir=RAW_DIR, *, recording_ids=None):
    """Yield (participant ID, recording ID, annotated raw, windows) per pair.

    Only open requested recording IDs when a filter is supplied.
    EEG stays on disk until read via raw[:, start_sample:stop_sample].
    """
    for participant_id, recording_id, psg, hypnogram in recording_pairs(raw_dir):
        if recording_ids is not None and recording_id not in recording_ids:
            continue
        raw = mne.io.read_raw_edf(psg, include=[CHANNEL], verbose="ERROR")
        raw.set_annotations(mne.read_annotations(hypnogram))
        yield participant_id, recording_id, raw, list(scored_windows(raw))


def scored_windows(raw):
    sfreq = raw.info["sfreq"]
    samples_per_window = round(WINDOW_SECONDS * sfreq)
    if not math.isclose(samples_per_window / sfreq, WINDOW_SECONDS):
        raise ValueError("A 30-second window must contain a whole number of samples.")

    previous_stop = 0
    for annotation in raw.annotations:
        description = annotation["description"]
        stage = STAGE_LABELS.get(description)
        if stage is None:
            continue

        onset = annotation["onset"] - raw.first_time
        end = onset + annotation["duration"]
        first = max(0, math.ceil(onset * sfreq))
        last = min(raw.n_times, math.floor(end * sfreq))
        for start in range(first, last - samples_per_window + 1, samples_per_window):
            stop = start + samples_per_window
            if start < previous_stop:
                raise ValueError("Scored windows overlap.")
            previous_stop = stop
            yield Window(start, stop, onset, end, stage, description)


def plot_window(raw, window):
    start, stop = window.start_sample, window.stop_sample
    sfreq = raw.info["sfreq"]
    start_seconds, stop_seconds = start / sfreq, stop / sfreq
    if not window.onset <= start_seconds < stop_seconds <= window.end:
        raise ValueError("The plotted window extends outside its expert annotation.")

    eeg, times = raw[:, start:stop]
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    ax.plot(times - start_seconds, eeg[0] * 1e6, linewidth=0.7)
    ax.set(
        title=f"{CHANNEL} | Start {start_seconds:g} s | Expert: {window.stage} ({window.description})",
        xlabel="Seconds from window start",
        ylabel="Amplitude (µV)",
        xlim=(0, WINDOW_SECONDS),
    )
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(
        f"Verified [{start_seconds:g}, {stop_seconds:g}) s is within "
        f"the {window.description} annotation [{window.onset:g}, {window.end:g}) s."
    )
    print(f"Plot: {PLOT_PATH}")


def main():
    stages = list(dict.fromkeys(STAGE_LABELS.values()))
    identities = ["participant_id", "recording_id"]
    metadata = []
    summary = []
    example = None
    for participant_id, recording_id, raw, windows in load_dataset():
        sfreq = raw.info["sfreq"]
        counts = Counter(window.stage for window in windows)
        summary.append([participant_id, recording_id, *(counts[stage] for stage in stages)])
        metadata.extend(
            [participant_id, recording_id, window.start_sample / sfreq, window.stage]
            for window in windows
        )
        print(f"{recording_id}: {sfreq:g} Hz, {round(WINDOW_SECONDS * sfreq)} samples per window")

        for window in windows:
            if example is None or (example[1].stage == "Wake" and window.stage != "Wake"):
                example = raw, window
            if example[1].stage != "Wake":
                break

    if not summary:
        raise ValueError(f"No complete Sleep-EDF file pairs found in {RAW_DIR}.")

    dataset_tables = [
        (WINDOWS_PATH, [*identities, "start_seconds", "stage"], metadata),
        (SUMMARY_PATH, [*identities, *stages], summary),
    ]
    for path, fields, rows in dataset_tables:
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(fields)
            writer.writerows(rows)

    print(SUMMARY_PATH.read_text(encoding="utf-8").rstrip())
    print(f"Distinct participants: {len({row[0] for row in summary})}")
    if example is not None:
        plot_window(*example)
    else:
        print("No complete scored windows to plot.")


if __name__ == "__main__":
    main()
