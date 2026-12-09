"""Export model-ready grayscale PNGs from the saved ViT validation windows."""

from pathlib import Path
import sys

import hashlib
from random import Random

from PIL import Image
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_vit_spectrogram as vit
from src.paths import DATA_DIR
from models.vit_loader import load_inference_model, predict_spectrograms
from src.train_bandpower import ASSIGNMENTS, STAGES, selected_features
from models.vit_app_worker import load_png, predict_png

OUT = DATA_DIR / "spectrogram_examples"
SEED = 42


def main():
    model = load_inference_model()
    settings = model[2]
    if (
        settings["selection_sha256"] != hashlib.sha256(vit.SELECTION.read_bytes()).hexdigest()
        or settings["assignments_sha256"] != hashlib.sha256(ASSIGNMENTS.read_bytes()).hexdigest()
    ):
        raise ValueError("The saved selection or participant assignments differ from the ViT run.")
    features, labels, ids = selected_features(
        vit.SELECTION, transform=vit.log_spectrogram, include_window_ids=True,
        splits=("validation",),
    )
    spectra = features["validation"]
    expert = labels["validation"]
    windows = ids["validation"]
    if len(windows) != 150 or len(set(windows)) != 150:
        raise ValueError("Expected the 150 unique saved validation windows.")

    rng = Random(SEED)
    chosen = []
    for stage in STAGES:
        candidates = sorted((index for index, label in enumerate(expert) if label == stage), key=windows.__getitem__)
        for number, index in enumerate(rng.sample(candidates, 2), start=1):
            chosen.append((f"{stage}_{number:02d}.png", index))

    expected = predict_spectrograms(model, [spectra[index] for _, index in chosen])
    OUT.mkdir(exist_ok=True)
    rows = []
    mismatches = []
    for (filename, index), source_prediction in zip(chosen, expected):
        participant, recording, start = windows[index]
        gray = vit.scale_spectrogram(torch.from_numpy(spectra[index]), settings)
        if tuple(gray.shape) != (90, 29):
            raise ValueError("Expected 90 frequency rows and 29 time columns.")
        pixels = (gray * 255).round().to(torch.uint8).numpy()
        path = OUT / filename
        Image.fromarray(pixels).save(path, format="PNG")
        decoded = load_png(path)[0]
        # Check the exact orientation and intensity of the round trip.
        torch.testing.assert_close(decoded, torch.from_numpy(pixels).float() / 255, rtol=0, atol=0)
        quantization_error = float((decoded - gray).abs().max())
        if quantization_error > 0.5 / 255 + 1e-7:
            raise ValueError(f"PNG quantization exceeds the 8-bit rounding limit for {filename}.")
        prediction, = predict_png(model, path)
        if prediction != source_prediction:
            mismatches.append((filename, STAGES[source_prediction], STAGES[prediction], quantization_error))
        rows.append({
            "filename": filename,
            "participant_id": participant,
            "recording_id": recording,
            "window_start_seconds": start,
            "expert_label": expert[index],
            "vit_prediction": STAGES[prediction],
        })

    manifest = OUT / "manifest.csv"
    vit.cnn.write_csv(manifest, tuple(rows[0]), rows)
    print(manifest.read_text(), end="")
    print(f"Website accepted {len(rows)} PNGs. {len(rows) - len(mismatches)} predictions matched source EEG.")
    for filename, source, uploaded, error in mismatches:
        print(
            f"{filename}: source {source}, PNG {uploaded}; "
            f"orientation and scaling verified, max 8-bit intensity error {error:.6f}"
        )


if __name__ == "__main__":
    main()
