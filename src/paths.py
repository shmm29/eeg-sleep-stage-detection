"""Repository paths shared by the app and research scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
INTERMEDIATE_MODELS = MODELS_DIR / "intermediate"
EXPERIMENTS_DIR = ROOT / "docs" / "experiments"
CNN_RESULTS = EXPERIMENTS_DIR / "cnn"
CNN_INTERMEDIATE = INTERMEDIATE_MODELS / "cnn"
VIT_MODELS = MODELS_DIR / "vit_spectrogram"
VIT_INTERMEDIATE = INTERMEDIATE_MODELS / "vit_spectrogram"
VIT_RESULTS = EXPERIMENTS_DIR / "vit_spectrogram"
