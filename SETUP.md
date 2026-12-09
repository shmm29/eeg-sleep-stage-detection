# Setup

## Access the deployed application

The application is available at [EEG Sleep Stage Detection](https://eeg-sleep-stage-detection.streamlit.app/). No local installation is required to use the deployed website. The following instructions are for users who wish to run the application locally, reproduce the inference pipeline, or modify the source code.

## 1. Check prerequisites

Use Git and Python 3.13, the version specified for the Streamlit deployment. Inference runs on CPU. On Apple Silicon, use a native ARM64 Python interpreter. The pinned PyTorch release has ARM64 macOS wheels, so use a Linux environment if you have an Intel Mac. On Linux, `requirements.txt` selects CPU wheels from the PyTorch package index. Some Linux distributions package venv support separately, so install the venv package for your Python 3.13 interpreter if environment creation fails. [PyTorch 2.7.1 wheels](https://pypi.org/project/torch/2.7.1/#files)

## 2. Clone the repository and create an environment

```sh
git clone https://github.com/shmm29/eeg-sleep-stage-detection.git
cd eeg-sleep-stage-detection
python3.13 -m venv .venv
source .venv/bin/activate
python --version
```

## 3. Install dependencies

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file includes Streamlit, Altair, Matplotlib, MNE, NumPy, SciPy, scikit-learn, joblib, Pillow, PyTorch, and Torchvision. Pip resolves their transitive dependencies.

## 4. Run the app

```sh
python -m streamlit run app.py
```

Open `http://localhost:8501`. Choose **Try an example**, then **Score example** to compare the CNN predictions with expert labels. To try the ViT, choose **Upload your own** and upload `data/spectrogram_examples/N2_01.png` in the spectrogram section. The saved manifest records an expected prediction of **N2** for this input.

## Models and bundled data

- The repository includes the checkpoint for my custom-trained 1D CNN (`models/cnn_1d_5000_batch_16.pt`), which contains the trained model weights and waveform normalization statistics. It also includes the custom-trained ViT classification head `models/vit_spectrogram/linear_head.pt`, its settings in `models/vit_spectrogram/preprocessing.json`, and its provenance table in `docs/experiments/vit_spectrogram/learning_rate_validation_comparison.csv`. Keep these files in their repository locations.
- The first spectrogram prediction loads Torchvision’s ImageNet-pretrained ViT-B/32 weights. If the weights are missing from the Torch cache, Torchvision downloads the approximately 337 MB file over HTTPS. Later runs can reuse the cached file. If the machine cannot reach the download host, obtain the official file elsewhere and set `EEG_VIT_WEIGHTS` to its absolute path before starting Streamlit. [Official backbone weights](https://download.pytorch.org/models/vit_b_32-d86f8d99.pth) · [Deployment notes and checksum](docs/DEPLOYMENT.md#official-vit-weights-on-first-use)
- `data/examples/` contains the five built-in 10-minute Sleep-EDF excerpts and their corresponding expert-label JSON files for the **Try an example** page. The app uses `demo_clips.json` as its example catalog.
- `data/spectrogram_examples/` contains sample spectrogram PNGs and their manifest. Users can manually upload these PNGs through the **Upload your own** page to test the ViT model.
- `data/raw/` contains the original Sleep-EDF data used during project development. It is not included in the GitHub repository and is not required to run the application locally or use the deployed website. Users only need to obtain the original dataset separately if they wish to reproduce the relevant data preparation and model training experiments. Neither inference workflow requires retraining; the ViT requires the pretrained backbone described above.

## Research scripts

Run research modules from the repository root with `python -m`, for example `python -m src.train_bandpower --help`. Data preparation modules are under `data/` and use the metadata in that directory. Experiment scripts require the original Sleep-EDF recordings and may also need prior checkpoints or caches in `models/intermediate/`. See the [experiment archive](docs/experiments/EXPERIMENT_ARCHIVE.md) for saved results.

## Troubleshooting

- **Package or module errors.** Confirm `python --version` shows 3.13 and `python -m pip --version` points into `.venv`. If pip reports a missing PyTorch wheel, check the interpreter architecture and access to `download.pytorch.org`.
- **ViT stalls or fails on first use.** Allow time for the backbone download. If the cache is unwritable, set `TORCH_HOME` to a writable directory before starting Streamlit. If a download fails its hash check, remove that cached weight file and retry, or use the official file via `EEG_VIT_WEIGHTS`.
- **An EDF upload fails.** Use a PSG EDF containing the `EEG Fpz-Cz` channel at 100 Hz with at least one complete 30-second window. To verify the app works with a known input, score a bundled example first.
