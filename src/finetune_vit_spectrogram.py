"""Fine-tune only the last ViT block and the selected Sleep-EDF head."""

from pathlib import Path
import sys

import hashlib

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import VIT_INTERMEDIATE, VIT_RESULTS
from src import train_cnn_1d as cnn
from src import train_vit_spectrogram as vit

ORIGINAL_HEAD = VIT_INTERMEDIATE / "linear_head_lr_0p00125.pt"
CHECKPOINT = VIT_INTERMEDIATE / "last_block_finetuned.pt"
COMPARISON = VIT_RESULTS / "last_block_finetuned_validation.csv"
BLOCK_LR = 1e-5
HEAD_LR = 1e-4
MAX_EPOCHS = 25
PATIENCE = 5


class LastBlockHead(nn.Module):
    def __init__(self, block, norm, classifier):
        super().__init__()
        self.block = block
        self.norm = norm
        self.classifier = classifier

    def forward(self, tokens):
        return self.classifier(self.norm(self.block(tokens))[:, 0])


def frozen_digest(backbone, last_block_name):
    digest = hashlib.sha256()
    prefix = f"encoder.layers.{last_block_name}."
    for name, tensor in backbone.state_dict().items():
        if not name.startswith(prefix):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_tokens(backbone, cache):
    spectra, labels, ids = vit.selected_features(
        vit.SELECTION, transform=vit.log_spectrogram, include_window_ids=True
    )
    data = {}
    prefix = backbone.encoder.layers[:-1]
    for split in vit.SPLITS:
        if labels[split] != cache["labels"][split] or ids[split] != cache["window_ids"][split]:
            raise ValueError(f"{split} windows differ from the original embedding cache.")
        batches = []
        with torch.no_grad():
            for batch in torch.from_numpy(np.stack(spectra[split])).split(16):
                images = vit.spectrogram_images(batch, cache["settings"])
                patches = backbone._process_input(images)
                tokens = torch.cat((backbone.class_token.expand(len(batch), -1, -1), patches), dim=1)
                tokens = backbone.encoder.dropout(tokens + backbone.encoder.pos_embedding)
                batches.append(prefix(tokens))
            activations = torch.cat(batches)
            reconstructed = backbone.encoder.ln(backbone.encoder.layers[-1](activations))[:, 0]
        torch.testing.assert_close(reconstructed, cache["embeddings"][split], rtol=1e-4, atol=1e-4)
        targets = torch.tensor([cnn.STAGES.index(stage) for stage in labels[split]])
        data[split] = TensorDataset(activations, targets)
        print(f"Verified {len(targets)} {split} spectrograms against frozen embeddings.", flush=True)
    return data


def metrics(name, epoch, actual, predicted):
    precision = precision_score(actual, predicted, labels=cnn.CLASS_IDS, average=None, zero_division=0)
    recall = recall_score(actual, predicted, labels=cnn.CLASS_IDS, average=None, zero_division=0)
    n1 = cnn.STAGES.index("N1")
    n1_correct = sum(a == p == n1 for a, p in zip(actual, predicted))
    return {
        "model": name, "checkpoint_epoch": epoch,
        "macro_f1": cnn.macro_f1(actual, predicted),
        "overall_accuracy": accuracy_score(actual, predicted),
        "n1_correct_out_of_10": f"{n1_correct}/{actual.count(n1)}",
        **{f"{stage}_precision": value for stage, value in zip(cnn.STAGES, precision)},
        **{f"{stage}_recall": value for stage, value in zip(cnn.STAGES, recall)},
    }


def main():
    VIT_INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cnn.seed_all()
    device = torch.device("cpu")
    cache = torch.load(vit.CACHE, map_location="cpu", weights_only=True)
    vit.checked_validation_loader(cache)
    saved = torch.load(ORIGINAL_HEAD, map_location="cpu", weights_only=True)
    settings = cache["settings"]
    if (
        saved["preprocessing"] != settings or saved["backbone_sha256"] != cache["backbone_sha256"]
        or saved["stages"] != list(cnn.STAGES) or saved["starting_learning_rate"] != 0.00125
        or saved["training_loss"] != "unweighted cross-entropy"
        or settings["selection_sha256"] != hashlib.sha256(vit.SELECTION.read_bytes()).hexdigest()
        or settings["assignments_sha256"] != hashlib.sha256(vit.ASSIGNMENTS.read_bytes()).hexdigest()
    ):
        raise ValueError("The selected head, preprocessing, and cached embeddings do not match.")
    backbone = vit.load_backbone()
    if vit.state_digest(backbone) != saved["backbone_sha256"]:
        raise ValueError("The pretrained backbone does not match the frozen head.")
    block_name, block = list(backbone.encoder.layers.named_children())[-1]
    before = frozen_digest(backbone, block_name)
    initial_block = vit.state_digest(block)
    data = load_tokens(backbone, cache)
    classifier = nn.Linear(backbone.hidden_dim, len(cnn.STAGES))
    classifier.load_state_dict(saved["head_state_dict"])
    model = LastBlockHead(block.requires_grad_(True), backbone.encoder.ln, classifier)
    train = DataLoader(data["train"], batch_size=32, shuffle=True,
                       generator=torch.Generator().manual_seed(cnn.SEED))
    validation = DataLoader(data["validation"], batch_size=32, shuffle=False)
    loss_fn = nn.CrossEntropyLoss()
    loss, actual, predicted = cnn.pass_batches(model, validation, loss_fn, device)
    loader = vit.checked_validation_loader(cache)
    frozen_actual, frozen_predicted, _ = vit.evaluate_head(ORIGINAL_HEAD, loader, backbone.hidden_dim, cache)
    if actual != frozen_actual or predicted != frozen_predicted:
        raise ValueError("Split encoder does not reproduce predictions from the frozen model.")
    baseline = metrics("Frozen ViT", saved["epoch"], actual, predicted)
    print(f"Verified frozen baseline macro F1 {baseline['macro_f1']:.6f}, validation loss {loss:.6f}.", flush=True)

    optimizer = torch.optim.AdamW([
        {"params": model.block.parameters(), "lr": BLOCK_LR},
        {"params": model.classifier.parameters(), "lr": HEAD_LR},
    ], weight_decay=0)
    history = []
    best = float("inf")
    stale = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, _, _ = cnn.pass_batches(model, train, loss_fn, device, optimizer)
        val_loss, actual, predicted = cnn.pass_batches(model, validation, loss_fn, device)
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError(f"Non-finite fine-tuning loss at epoch {epoch}.")
        f1 = cnn.macro_f1(actual, predicted)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss, "macro_f1": f1})
        print(f"Epoch {epoch:02d}: train loss {train_loss:.6f}, validation loss {val_loss:.6f}, macro F1 {f1:.6f}", flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({
                "last_block": block_name,
                "last_block_state_dict": model.block.state_dict(),
                "head_state_dict": model.classifier.state_dict(),
                "backbone_sha256": saved["backbone_sha256"],
                "frozen_parameters_sha256": before,
                "preprocessing": settings,
                "stages": list(cnn.STAGES),
                "starting_head": str(ORIGINAL_HEAD),
                "block_lr": BLOCK_LR, "head_lr": HEAD_LR,
                "epoch": epoch, "validation_loss": val_loss,
            }, CHECKPOINT)
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    restored = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.block.load_state_dict(restored["last_block_state_dict"])
    model.classifier.load_state_dict(restored["head_state_dict"])
    if frozen_digest(backbone, block_name) != before or vit.state_digest(block) == initial_block:
        raise RuntimeError("Weight verification failed after fine-tuning.")
    _, actual, predicted = cnn.pass_batches(model, validation, loss_fn, device)
    tuned = metrics("ViT last block + head fine-tuned", restored["epoch"], actual, predicted)
    cnn.write_csv(COMPARISON, tuple(baseline), [baseline, tuned])
    cnn.write_csv(VIT_RESULTS / "last_block_finetuned_epochs.csv", tuple(history[0]), history)
    print(f"Verified frozen weights unchanged. Restored epoch {restored['epoch']} of {len(history)}.")
    print(CHECKPOINT)
    print(COMPARISON.read_text(), end="")


if __name__ == "__main__":
    main()
