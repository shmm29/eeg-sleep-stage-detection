"""Serve the two saved CPU classifiers outside Streamlit's Arrow runtime."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

# Arrow is optional for inference, and its native libraries belong to the UI process.
if __name__ == "__main__":
    sys.modules["pyarrow"] = None

import numpy as np
import torch

if __package__:
    from . import train_cnn_1d as cnn
    from .spectrogram_png import read_spectrogram_png
    from .evaluate_vit_final_test import HEAD, load_inference_model
    from .train_vit_spectrogram import SETTINGS_PATH, grayscale_images
else:
    import train_cnn_1d as cnn
    from spectrogram_png import read_spectrogram_png
    from evaluate_vit_final_test import HEAD, load_inference_model
    from train_vit_spectrogram import SETTINGS_PATH, grayscale_images

CNN_CHECKPOINT = cnn.ROOT / "cnn_1d_balanced_900_rem_weight_1p25_sgd.pt"
WEBSITE_CNN_CHECKPOINT = cnn.ROOT / "cnn_1d_5000_batch_16.pt"


def load_cnn(path=CNN_CHECKPOINT):
    torch.set_num_threads(2)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["stages"] != list(cnn.STAGES)
        or saved["optimizer"] != "SGD"
        or saved["starting_learning_rate"] != 0.01
        or saved["class_weights"] != [1.0, 1.0, 1.0, 1.0, 1.25]
    ):
        raise ValueError("The checkpoint must be a compatible single-window SGD CNN with REM weight 1.25.")
    model = cnn.SleepCNN()
    model.load_state_dict(saved["model_state_dict"])
    return model.requires_grad_(False).eval(), saved["input_mean"], saved["input_std"]


def predict_cnn(model, eeg, progress=None):
    network, mean, scale = model
    eeg = np.asarray(eeg)
    if eeg.ndim != 2 or eeg.shape[1] != cnn.WINDOW_SAMPLES or not np.isfinite(eeg).all():
        raise ValueError("Every CNN window must contain 3,000 finite raw EEG samples.")
    predicted = []
    with torch.inference_mode():
        for start in range(0, len(eeg), cnn.BATCH_SIZE):
            batch = cnn.scale_waveforms(eeg[start:start + cnn.BATCH_SIZE], mean, scale)
            predicted.extend(network(batch).argmax(dim=1).tolist())
            if progress is not None:
                progress(len(predicted), len(eeg))
    return predicted


def load_png(path):
    return torch.from_numpy(read_spectrogram_png(path))[None]


def predict_png(model, path):
    backbone, head, settings = model
    images = grayscale_images(load_png(path), settings)
    with torch.inference_mode():
        return head(backbone(images)).argmax(dim=1).tolist()


def send(**message):
    print(json.dumps(message), flush=True)


def main():
    kind, *paths = sys.argv[1:]
    try:
        with redirect_stdout(sys.stderr):
            if kind == "cnn":
                checkpoint = Path(paths[0]) if paths[0] else WEBSITE_CNN_CHECKPOINT
                model = load_cnn(checkpoint)
                print(f"Loaded CNN checkpoint: {checkpoint.resolve()}")
            elif kind == "vit":
                head, settings, weights = paths
                checkpoint = Path(head) if head else HEAD
                model = load_inference_model(
                    checkpoint,
                    Path(settings) if settings else SETTINGS_PATH,
                    Path(weights) if weights else None,
                )
                print(f"Loaded ViT head checkpoint: {checkpoint.resolve()}")
            else:
                raise ValueError(f"Unknown classifier: {kind}")
    except Exception as error:
        send(error=str(error))
        return
    send(ready=True)

    def progress(done, total):
        print(json.dumps({"progress": [done, total]}), file=sys.__stdout__, flush=True)

    for line in sys.stdin:
        try:
            path = json.loads(line)["input"]
            with redirect_stdout(sys.stderr):
                if kind == "cnn":
                    predictions = predict_cnn(model, np.load(path, allow_pickle=False), progress)
                else:
                    predictions = predict_png(model, path)
            send(predictions=predictions)
        except Exception as error:
            send(error=str(error))


if __name__ == "__main__":
    main()
