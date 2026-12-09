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

PARTICIPANT_SPLITS = DATA_DIR / "participant_splits.csv"
DEMO_CLIP_CATALOG = DATA_DIR / "examples" / "demo_clips.json"
WEBSITE_CNN_CHECKPOINT = MODELS_DIR / "cnn_1d_5000_batch_16.pt"
VIT_HEAD = VIT_MODELS / "linear_head.pt"
VIT_PREPROCESSING = VIT_MODELS / "preprocessing.json"
VIT_HEAD_PROVENANCE = VIT_RESULTS / "learning_rate_validation_comparison.csv"
