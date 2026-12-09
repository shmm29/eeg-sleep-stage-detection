"""Fit an unweighted linear head on frozen ImageNet ViT spectrogram embeddings."""

import sys

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.signal import spectrogram
from sklearn.metrics import accuracy_score, precision_score, recall_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import train_cnn_1d as cnn
from src.paths import CNN_RESULTS, VIT_INTERMEDIATE, VIT_MODELS, VIT_RESULTS
from src.train_bandpower import ASSIGNMENTS, selected_features
from src.train_cnn_expanded import SELECTION

CACHE = VIT_INTERMEDIATE / "embeddings.pt"
SETTINGS_PATH = VIT_MODELS / "preprocessing.json"
SAMPLE_PATH = VIT_RESULTS / "sample_spectrogram.png"
SPLITS = ("train", "validation")
HEAD_LR = 0.001
MODEL = "torchvision.models.vit_b_32"
WEIGHTS = "ViT_B_32_Weights.IMAGENET1K_V1"
WEIGHTS_URL = "https://download.pytorch.org/models/vit_b_32-d86f8d99.pth"
SETTINGS = {
    "version": 1,
    "channel": "EEG Fpz-Cz",
    "sample_rate_hz": 100,
    "samples_per_window": 3000,
    "segment_samples": 200,
    "overlap_samples": 100,
    "window": "periodic Hann",
    "detrend": "constant",
    "power_scaling": "one-sided PSD in V²/Hz",
    "log_transform": "10 * log10(max(PSD, 1e-20))",
    "frequency_hz_inclusive": [0.5, 45],
    "axis_order": ["ascending frequency", "ascending time"],
    "clip_percentiles_training_only": [1, 99],
    "grayscale_range": [0, 1],
    "input_size": [224, 224],
    "resize": "bilinear direct resize with antialiasing, no crop",
    "channels": "grayscale repeated three times before normalization",
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],
    "model": MODEL,
    "weights": WEIGHTS,
    "weights_url": WEIGHTS_URL,
    "embedding": "final normalized class token before ImageNet classifier",
}


def log_spectrogram(eeg, sfreq):
    cnn.waveform(eeg, sfreq)
    freqs, times, power = spectrogram(
        eeg, fs=sfreq, window="hann", nperseg=200, noverlap=100,
        detrend="constant", scaling="density", mode="psd",
    )
    keep = (freqs >= 0.5) & (freqs <= 45)
    return (10 * np.log10(np.maximum(power[keep], 1e-20))).astype(np.float32)


def prepare(settings):
    features, labels, ids = selected_features(SELECTION, transform=log_spectrogram, include_window_ids=True)
    spectra = {split: np.stack(features[split]) for split in SPLITS}
    if [len(spectra[split]) for split in SPLITS] != [900, 150]:
        raise ValueError("Expected 900 training windows and 150 validation windows.")
    low, high = (float(value) for value in np.percentile(spectra["train"], [1, 99]))
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Invalid training spectrogram scaling range.")
    settings = {**settings, "clip_range_db": [low, high]}
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    _, recording, start = ids["train"][0]
    figure, ax = cnn.plt.subplots(figsize=(8, 4), layout="constrained")
    plot = ax.imshow(
        spectra["train"][0], aspect="auto", origin="lower", cmap="gray",
        extent=(0.5, 29.5, 0.25, 45.25), vmin=low, vmax=high,
    )
    ax.set(xlabel="Seconds in window", ylabel="Frequency (Hz)",
           title=f"{recording} at {start:g} s · {labels['train'][0]}")
    figure.colorbar(plot, ax=ax, label="Power spectral density (dB re 1 V²/Hz)")
    figure.savefig(SAMPLE_PATH, dpi=150)
    cnn.plt.close(figure)
    return spectra, labels, ids, settings


def load_backbone(weights_path=None):
    from torchvision.models import ViT_B_32_Weights, vit_b_32

    weights = ViT_B_32_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    if (
        weights.url != WEIGHTS_URL
        or list(transform.crop_size) != [224]
        or list(transform.mean) != SETTINGS["imagenet_mean"]
        or list(transform.std) != SETTINGS["imagenet_std"]
    ):
        raise ValueError("Installed torchvision preprocessing differs from recorded settings.")
    # Assign the pretrained tensors directly to avoid allocating a second ViT
    # on CPU during startup on memory-constrained hosts.
    with torch.device("meta"):
        model = vit_b_32(weights=None)
    state = (
        weights.get_state_dict(progress=True, check_hash=True, map_location="cpu")
        if weights_path is None
        else torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    model.load_state_dict(state, assign=True)
    model.heads = nn.Identity()
    return model.requires_grad_(False).eval()


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def grayscale_images(gray, settings):
    """Resize grayscale arrays in [0, 1] and apply the saved ImageNet transform."""
    mean = torch.tensor(settings["imagenet_mean"])[None, :, None, None]
    std = torch.tensor(settings["imagenet_std"])[None, :, None, None]
    image = F.interpolate(
        gray[:, None], size=tuple(settings["input_size"]), mode="bilinear",
        align_corners=False, antialias=True,
    ).repeat(1, 3, 1, 1)
    return (image - mean) / std


def scale_spectrogram(batch, settings):
    """Clip log-power values to the saved training intensity range."""
    low, high = settings["clip_range_db"]
    return ((batch - low) / (high - low)).clamp(0, 1)


def spectrogram_images(batch, settings):
    return grayscale_images(scale_spectrogram(batch, settings), settings)


def embed(backbone, spectra, settings, progress=None):
    before = state_digest(backbone)
    embeddings = {}
    for split, spectrograms in spectra.items():
        batches = []
        with torch.inference_mode():
            for start, batch in enumerate(torch.from_numpy(spectrograms).split(16)):
                batches.append(backbone(spectrogram_images(batch, settings)))
                if progress is not None:
                    progress(min(start * 16 + len(batch), len(spectrograms)), len(spectrograms))
        embeddings[split] = torch.cat(batches)
        print(f"Extracted {len(embeddings[split])} {split} embeddings.", flush=True)
    after = state_digest(backbone)
    if before != after or any(module.training for module in backbone.modules()) or any(
        parameter.requires_grad or parameter.grad is not None for parameter in backbone.parameters()
    ):
        raise RuntimeError("The ViT backbone did not remain frozen in evaluation mode.")
    return embeddings, before


def evaluate_head(checkpoint, validation, width, cache):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        saved["stages"] != list(cnn.STAGES)
        or saved["backbone_sha256"] != cache["backbone_sha256"]
        or saved["preprocessing"] != cache["settings"]
    ):
        raise ValueError(f"Head does not match the cached embeddings: {checkpoint}.")
    head = nn.Linear(width, len(cnn.STAGES))
    head.load_state_dict(saved["head_state_dict"])
    _, actual, predicted = cnn.pass_batches(head, validation, nn.CrossEntropyLoss(), torch.device("cpu"))
    return actual, predicted, saved["epoch"]


def fit_head(cache, *, checkpoint=None, n1_weight=1.0, learning_rate=HEAD_LR):
    data = {}
    for split in SPLITS:
        x = cache["embeddings"][split]
        y = torch.tensor([cnn.STAGES.index(stage) for stage in cache["labels"][split]])
        if len(x) != len(y) or len(x) != len(cache["window_ids"][split]):
            raise ValueError(f"Embedding cache rows do not align for {split}.")
        data[split] = TensorDataset(x, y)

    cnn.seed_all()
    head = nn.Linear(data["train"].tensors[0].shape[1], len(cnn.STAGES))
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=0)
    validation_loss = nn.CrossEntropyLoss()
    weights = [n1_weight if stage == "N1" else 1.0 for stage in cnn.STAGES]
    training_loss = nn.CrossEntropyLoss(
        weight=torch.tensor(weights) if n1_weight != 1.0 else None
    )
    train = DataLoader(data["train"], batch_size=32, shuffle=True,
                       generator=torch.Generator().manual_seed(cnn.SEED))
    validation = DataLoader(data["validation"], batch_size=32, shuffle=False)
    device = torch.device("cpu")
    original_run = checkpoint is None
    checkpoint = VIT_MODELS / "linear_head.pt" if original_run else checkpoint
    best = float("inf")
    for epoch in range(1, 51):
        cnn.pass_batches(head, train, training_loss, device, optimizer)
        val_loss, _, _ = cnn.pass_batches(head, validation, validation_loss, device)
        if val_loss < best:
            best = val_loss
            torch.save({
                "head_state_dict": head.state_dict(), "epoch": epoch,
                "stages": list(cnn.STAGES), "preprocessing": cache["settings"],
                "backbone_sha256": cache["backbone_sha256"],
                "training_loss": "unweighted cross-entropy" if n1_weight == 1.0 else "weighted cross-entropy",
                "class_weights": weights,
                "starting_learning_rate": learning_rate,
            }, checkpoint)
    result = evaluate_head(checkpoint, validation, head.in_features, cache)
    if original_run:
        report(*result)
    return result


def checked_validation_loader(cache):
    with SELECTION.open(newline="", encoding="utf-8") as source:
        expected = {split: {} for split in SPLITS}
        for row in csv.DictReader(source):
            if row["split"] in expected:
                window_id = (row["participant_id"], row["recording_id"], float(row["start_seconds"]))
                expected[row["split"]][window_id] = row["stage"]
    for split, count in zip(SPLITS, (900, 150)):
        ids, labels = cache["window_ids"][split], cache["labels"][split]
        if len(ids) != count or len(labels) != count or len(cache["embeddings"][split]) != count:
            raise ValueError(f"Expected {count} aligned cached {split} rows.")
        if len(set(ids)) != count or dict(zip(ids, labels)) != expected[split]:
            raise ValueError(f"Cached {split} windows or labels differ from the expanded selection.")

    targets = torch.tensor([cnn.STAGES.index(stage) for stage in cache["labels"]["validation"]])
    features = cache["embeddings"]["validation"]
    return DataLoader(TensorDataset(features, targets), batch_size=32, shuffle=False)


def sweep_n1(cache):
    loader = checked_validation_loader(cache)
    original = VIT_MODELS / "linear_head.pt"
    actual, predicted, epoch = evaluate_head(original, loader, loader.dataset.tensors[0].shape[1], cache)
    runs = [(1.0, original, actual, predicted, epoch)]
    for weight in (1.1, 1.25):
        checkpoint = VIT_INTERMEDIATE / f"linear_head_n1_{str(weight).replace('.', 'p')}.pt"
        runs.append((weight, checkpoint, *fit_head(cache, checkpoint=checkpoint, n1_weight=weight)))

    n1 = cnn.STAGES.index("N1")
    rows = []
    for weight, checkpoint, actual, predicted, epoch in runs:
        if actual.count(n1) != 10:
            raise ValueError("Expected ten N1 validation windows.")
        correct = sum(a == p == n1 for a, p in zip(actual, predicted))
        rows.append({
            "n1_weight": weight, "best_epoch": epoch,
            "macro_f1": cnn.macro_f1(actual, predicted),
            "overall_accuracy": accuracy_score(actual, predicted),
            "n1_precision": precision_score(actual, predicted, labels=[n1], average="macro", zero_division=0),
            "n1_recall": correct / 10, "n1_correct_out_of_10": f"{correct}/10",
            "checkpoint": str(checkpoint),
        })
    path = VIT_RESULTS / "n1_weight_validation_comparison.csv"
    cnn.write_csv(path, tuple(rows[0]), rows)
    print(path.read_text(), end="")


def sweep_learning_rate(cache):
    loader = checked_validation_loader(cache)
    rates = {factor: HEAD_LR * factor for factor in (0.75, 1.0, 1.25)}
    print("Starting learning rates: " + ", ".join(
        f"{factor:g}x = {rate:g}" for factor, rate in rates.items()
    ), flush=True)

    original = VIT_MODELS / "linear_head.pt"
    width = loader.dataset.tensors[0].shape[1]
    baseline = evaluate_head(original, loader, width, cache)
    saved = torch.load(original, map_location="cpu", weights_only=True)
    if saved["training_loss"] != "unweighted cross-entropy":
        raise ValueError("Expected the original unweighted head.")
    # Verify the legacy checkpoint under the original settings before reusing it.
    with TemporaryDirectory() as directory:
        verification = Path(directory) / "original_rate_verification.pt"
        fit_head(cache, checkpoint=verification)
        replay = torch.load(verification, map_location="cpu", weights_only=True)
        if saved["epoch"] != replay["epoch"] or any(
            not torch.equal(tensor, replay["head_state_dict"][name])
            for name, tensor in saved["head_state_dict"].items()
        ):
            raise ValueError("The original head did not reproduce under the documented settings.")
    print("Verified original checkpoint by exact reproduction.", flush=True)

    rows = []
    n1 = cnn.STAGES.index("N1")
    for factor, rate in rates.items():
        if factor == 1.0:
            checkpoint = original
            actual, predicted, epoch = baseline
        else:
            checkpoint = VIT_INTERMEDIATE / f"linear_head_lr_{str(rate).replace('.', 'p')}.pt"
            actual, predicted, epoch = fit_head(cache, checkpoint=checkpoint, learning_rate=rate)
        rows.append({
            "rate_multiplier": factor, "starting_learning_rate": rate, "best_epoch": epoch,
            "macro_f1": cnn.macro_f1(actual, predicted),
            "overall_accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": cnn.balanced_accuracy_score(actual, predicted),
            "n1_precision": precision_score(actual, predicted, labels=[n1], average="macro", zero_division=0),
            "n1_recall": recall_score(actual, predicted, labels=[n1], average="macro", zero_division=0),
            "checkpoint": str(checkpoint),
        })
    winner = max(rows, key=lambda row: (row["macro_f1"], row["rate_multiplier"] == 1.0))
    path = VIT_RESULTS / "learning_rate_validation_comparison.csv"
    cnn.write_csv(path, tuple(rows[0]), rows)
    print(path.read_text(), end="")
    print(f"Selected rate {winner['starting_learning_rate']:g}: {winner['checkpoint']}")


def report(actual, predicted, epoch):
    rem = cnn.STAGES.index("REM")
    recalls = recall_score(actual, predicted, labels=cnn.CLASS_IDS, average=None, zero_division=0)
    metrics = {
        "model": f"{MODEL} frozen + linear head",
        "training_loss": "unweighted cross-entropy",
        "best_epoch": epoch,
        "macro_f1": cnn.macro_f1(actual, predicted),
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": cnn.balanced_accuracy_score(actual, predicted),
        "cohen_kappa": cnn.cohen_kappa_score(actual, predicted, labels=cnn.CLASS_IDS),
        "rem_precision_percent": 100 * precision_score(actual, predicted, labels=[rem], average="macro", zero_division=0),
        **{f"recall_{stage}_percent": 100 * recall for stage, recall in zip(cnn.STAGES, recalls)},
    }
    with (CNN_RESULTS / "cnn_1d_balanced_900_rem_weight_sweep.csv").open(newline="", encoding="utf-8") as source:
        cnn_result = next(row for row in csv.DictReader(source) if float(row["rem_weight"]) == 1.25)
    comparison = {
        "model": "1D CNN (900 windows)",
        "training_loss": "cross-entropy, REM weight 1.25",
        "best_epoch": cnn_result["best_epoch"],
        "macro_f1": cnn_result["macro_f1"],
        "accuracy": cnn_result["overall_accuracy"],
        "balanced_accuracy": cnn_result["balanced_accuracy"],
        "cohen_kappa": "",
        "rem_precision_percent": 100 * float(cnn_result["rem_precision"]),
        "recall_REM_percent": cnn_result["rem_recall_percent"],
    }
    cnn.write_csv(VIT_RESULTS / "validation_metrics.csv", tuple(metrics), [metrics, comparison])
    figure, ax = cnn.plt.subplots(figsize=(6, 5), layout="constrained")
    cnn.ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=cnn.CLASS_IDS, display_labels=cnn.STAGES, cmap="Blues", ax=ax,
    )
    ax.set_title("Frozen ViT + linear head, validation")
    figure.savefig(VIT_RESULTS / "validation_confusion_matrix.png", dpi=150)
    cnn.plt.close(figure)
    print((VIT_RESULTS / "validation_metrics.csv").read_text(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--n1-sweep", action="store_true", help="Compare cached-embedding heads at N1 weights 1.0, 1.1 and 1.25.")
    sweep.add_argument("--learning-rate-sweep", action="store_true", help="Compare 0.75x, 1x and 1.25x the original head learning rate.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    VIT_INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    VIT_RESULTS.mkdir(parents=True, exist_ok=True)
    signature = {
        **SETTINGS,
        "selection_sha256": hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
        "assignments_sha256": hashlib.sha256(ASSIGNMENTS.read_bytes()).hexdigest(),
    }
    if CACHE.is_file():
        cache = torch.load(CACHE, map_location="cpu", weights_only=True)
        if all(cache["settings"].get(key) == value for key, value in signature.items()):
            print(f"Using verified frozen embeddings from {CACHE}.", flush=True)
            if args.n1_sweep:
                sweep_n1(cache)
            elif args.learning_rate_sweep:
                sweep_learning_rate(cache)
            else:
                fit_head(cache)
            return
    if args.n1_sweep or args.learning_rate_sweep:
        raise SystemExit("The sweep requires a matching existing embedding cache.")

    try:
        backbone = load_backbone()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Cannot load pretrained {MODEL} / {WEIGHTS}: {error}", flush=True)
        prepare(signature)
        raise SystemExit("Pretrained weights are required. No classifier was fitted.") from None

    import torchvision

    spectra, labels, ids, settings = prepare({
        **signature, "torch_version": str(torch.__version__), "torchvision_version": torchvision.__version__,
    })
    embeddings, digest = embed(backbone, spectra, settings)
    del backbone
    cache = {
        "embeddings": embeddings, "labels": labels, "window_ids": ids,
        "settings": settings, "backbone_sha256": digest,
    }
    torch.save(cache, CACHE)
    print(f"Frozen backbone SHA-256 before and after embedding: {digest}", flush=True)
    fit_head(cache)


if __name__ == "__main__":
    main()
