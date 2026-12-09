"""Package five verified ten-minute demos from local Sleep-EDF recordings."""

import csv
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import mne
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import DATA_DIR
from data.check_recording import CHANNEL, RAW_DIR, load_dataset, recording_pairs
from src.train_bandpower import ASSIGNMENTS, SAMPLE_RATE, STAGES, WINDOW_SAMPLES
from models.vit_app_worker import WEBSITE_CNN_CHECKPOINT, load_cnn, predict_cnn

FOLDER = DATA_DIR / "examples"
CATALOG = FOLDER / "demo_clips.json"
CLIP_WINDOWS = 20
PRESERVED_RECORDING = "SC4292G0"


def crop_edf(psg, raw, start_seconds):
    """Copy original Fpz-Cz digital samples and calibration into a short EDF."""
    with psg.open("rb") as source:
        header = bytearray(source.read(256))
        size, channels, seconds = int(header[184:192]), int(header[252:256]), float(header[244:252])
        signal_headers = source.read(size - 256)
        fields = []
        offset = 0
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            fields.append([signal_headers[offset + i * width:offset + (i + 1) * width] for i in range(channels)])
            offset += channels * width
        channel = [field.decode().strip() for field in fields[0]].index(CHANNEL)
        samples = [int(field) for field in fields[-2]]
        first_record = round(start_seconds / seconds)
        count = round(30 * CLIP_WINDOWS / seconds)
        if first_record * seconds != start_seconds or count * seconds != 30 * CLIP_WINDOWS:
            raise ValueError(f"The clip in {psg.name} must align with EDF records.")
        stride = sum(samples)
        source.seek(size + 2 * stride * first_record)
        packed = source.read(2 * stride * count)
    records = np.frombuffer(packed, dtype="<i2").reshape(count, stride)
    first_sample = sum(samples[:channel])
    eeg_bytes = records[:, first_sample:first_sample + samples[channel]].tobytes()
    date = raw.info["meas_date"] + timedelta(seconds=start_seconds)
    # MNE reads the extended EDF start date in preference to the short date.
    recording_id = header[88:168].decode().strip().split()
    if recording_id and recording_id[0] == "Startdate":
        recording_id[1] = date.strftime("%d-%b-%Y").upper()
        header[88:168] = " ".join(recording_id).ljust(80).encode("ascii")
    header[168:184] = date.strftime("%d.%m.%y%H.%M.%S").encode("ascii")
    header[184:192], header[236:244], header[252:256] = b"512     ", str(count).ljust(8).encode(), b"1   "
    return bytes(header) + b"".join(field[channel] for field in fields) + eeg_bytes, date


def choose_clips():
    current = json.loads(CATALOG.read_text(encoding="utf-8"))
    preserved = next(clip for clip in current["clips"] if clip["recording_id"] == PRESERVED_RECORDING)
    with ASSIGNMENTS.open(newline="", encoding="utf-8") as source:
        held_out = {row["participant_id"] for row in csv.DictReader(source) if row["split"] == "test"}
    pairs = {
        recording: (psg, hypnogram) for participant, recording, psg, hypnogram in recording_pairs(RAW_DIR)
        if participant in held_out
    }
    model = load_cnn(WEBSITE_CNN_CHECKPOINT)
    best = {}
    preserved_data = None
    for participant, recording, raw, windows in load_dataset(recording_ids=pairs):
        count = raw.n_times // WINDOW_SAMPLES
        eeg = raw.get_data(stop=count * WINDOW_SAMPLES)[0].reshape(count, WINDOW_SAMPLES)
        predictions = [STAGES[index] for index in predict_cnn(model, eeg)]
        by_start = {window.start_sample: window.stage for window in windows}
        labels = [by_start.get(i * WINDOW_SAMPLES) for i in range(count)]
        for i in range(count - CLIP_WINDOWS + 1):
            stages = labels[i:i + CLIP_WINDOWS]
            if None in stages:
                continue
            start = i * WINDOW_SAMPLES / SAMPLE_RATE
            expected = predictions[i:i + CLIP_WINDOWS]
            correct = sum(a == b for a, b in zip(stages, expected))
            variety = len(set(stages))
            transitions = sum(a != b for a, b in zip(stages, stages[1:]))
            rank = (variety > 1, correct >= 17, correct, variety, transitions, -start)
            info = {
                "recording_id": recording, "participant_id": participant, "start_seconds": start,
                "windows": CLIP_WINDOWS, "correct": correct,
                "stages": [stage for stage in STAGES if stage in stages],
                "edf": f"{recording}-clip.edf", "expert": f"{recording}-clip-expert.json",
            }
            if recording == PRESERVED_RECORDING and start == preserved["start_seconds"]:
                if correct != preserved["correct"] or correct < 17 or variety < 2:
                    raise ValueError("The existing SC4292G0 demo no longer meets the preservation criteria.")
                preserved_data = (rank, info, stages, expected, eeg[i:i + CLIP_WINDOWS].copy(), raw.info["meas_date"])
            if participant == PRESERVED_RECORDING[:5]:
                continue
            if participant not in best or rank > best[participant][0]:
                best[participant] = (rank, info, stages, expected, eeg[i:i + CLIP_WINDOWS].copy(), raw.info["meas_date"])
    if preserved_data is None or len(best) < 4:
        raise ValueError("The original recordings for five annotated held-out demos are required.")
    chosen = [preserved_data, *sorted(best.values(), key=lambda item: item[0], reverse=True)[:4]]
    chosen.sort(key=lambda item: item[0], reverse=True)
    return chosen, pairs, model


def package():
    chosen, pairs, model = choose_clips()
    clips = []
    with TemporaryDirectory() as temporary:
        for _, info, stages, expected, source_eeg, _ in chosen:
            recording = info["recording_id"]
            psg, hypnogram = pairs[recording]
            edf, expert = FOLDER / info["edf"], FOLDER / info["expert"]
            new = recording != PRESERVED_RECORDING
            path = edf
            if new:
                raw = mne.io.read_raw_edf(psg, include=[CHANNEL], verbose="ERROR")
                payload, date = crop_edf(psg, raw, info["start_seconds"])
                path = Path(temporary) / info["edf"]
                path.write_bytes(payload)
            bundled = mne.io.read_raw_edf(path, include=[CHANNEL], verbose="ERROR")
            if new and bundled.info["meas_date"] != date:
                raise ValueError(f"Incorrect cropped timestamp in {edf.name}.")
            if bundled.info["sfreq"] != SAMPLE_RATE or bundled.n_times != CLIP_WINDOWS * WINDOW_SAMPLES:
                raise ValueError(f"Incorrect crop length or sampling rate in {edf.name}.")
            eeg = bundled.get_data().reshape(CLIP_WINDOWS, WINDOW_SAMPLES)
            np.testing.assert_array_equal(eeg, source_eeg)
            actual = [STAGES[index] for index in predict_cnn(model, eeg)]
            if actual != expected:
                raise ValueError(f"CNN predictions changed after packaging {edf.name}.")
            metadata = {
                "recording_id": recording, "recording_start_seconds": info["start_seconds"],
                "expert_stages": stages, "source_psg": psg.name, "source_hypnogram": hypnogram.name,
            }
            if new:
                edf.write_bytes(payload)
                expert.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            elif json.loads(expert.read_text(encoding="utf-8")) != metadata:
                raise ValueError("The preserved demo's expert metadata changed.")
            clips.append(info)
            print(recording, info["participant_id"], info["start_seconds"], info["stages"],
                  f"{info['correct']}/20", bundled.info["meas_date"].isoformat(), flush=True)

    CATALOG.write_text(json.dumps({
        "checkpoint": WEBSITE_CNN_CHECKPOINT.name,
        "checkpoint_sha256": hashlib.sha256(WEBSITE_CNN_CHECKPOINT.read_bytes()).hexdigest(),
        "default_recording_id": clips[0]["recording_id"],
        "clips": clips,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    package()
