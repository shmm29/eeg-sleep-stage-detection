"""Load the original epoch-45 ViT head and its verified pretrained backbone."""

import csv
import json

import numpy as np
import torch
from torch import nn

from src import train_cnn_1d as cnn
from src import train_vit_spectrogram as vit
from src.paths import VIT_MODELS, VIT_RESULTS

HEAD = VIT_MODELS / "linear_head.pt"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def load_inference_model(head_path=HEAD, settings_path=vit.SETTINGS_PATH, weights_path=None):
    torch.set_num_threads(2)
    saved = torch.load(head_path, map_location="cpu", weights_only=True)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    original = next(
        row for row in read_rows(VIT_RESULTS / "learning_rate_validation_comparison.csv")
        if float(row["rate_multiplier"]) == 1.0
    )
    if (
        saved["epoch"] != 45 or saved["stages"] != list(cnn.STAGES)
        or saved["training_loss"] != "unweighted cross-entropy"
        or saved.get("starting_learning_rate", 0.001) != 0.001
        or float(original["starting_learning_rate"]) != 0.001
        or int(original["best_epoch"]) != saved["epoch"]
        or saved["preprocessing"] != settings
        or saved["backbone_sha256"] == ""
    ):
        raise ValueError("The saved head or preprocessing does not match the original run.")

    backbone = vit.load_backbone(weights_path)
    if vit.state_digest(backbone) != saved["backbone_sha256"]:
        raise ValueError("The pretrained backbone does not match the saved head.")
    head = nn.Linear(backbone.hidden_dim, len(cnn.STAGES))
    head.load_state_dict(saved["head_state_dict"])
    head.requires_grad_(False).eval()
    return backbone, head, settings


def predict_spectrograms(model, spectra, progress=None):
    backbone, head, settings = model
    embeddings, _ = vit.embed(backbone, {"inference": np.stack(spectra)}, settings, progress=progress)
    with torch.inference_mode():
        return head(embeddings["inference"]).argmax(dim=1).tolist()
