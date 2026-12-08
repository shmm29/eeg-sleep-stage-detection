# Streamlit Community Cloud

In [Create app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), choose the GitHub repository and branch containing this project, set the main file path to `app.py`, and select **Python 3.13** in Advanced settings. Leave Secrets empty and model/example path overrides unset for the packaged defaults. The root `requirements.txt` installs CPU PyTorch and Torchvision on Linux. The Mac-only `.venv/streamlit-native` path is unnecessary on Community Cloud.

## Files to commit

Run this from the root of your GitHub checkout:

```sh
git add -- app.py requirements.txt .streamlit/config.toml DEPLOYMENT.md \
  scripts/check_recording.py scripts/spectrogram_png.py scripts/train_bandpower.py \
  scripts/vit_app_worker.py scripts/train_cnn_1d.py scripts/evaluate_vit_final_test.py \
  scripts/train_vit_spectrogram.py scripts/train_cnn_expanded.py scripts/select_windows.py \
  scripts/train_cnn_full.py \
  cnn_1d_5000_batch_16.pt vit_spectrogram/linear_head.pt \
  vit_spectrogram/preprocessing.json vit_spectrogram/learning_rate_validation_comparison.csv \
  participant_splits.csv data/examples/demo_clips.json \
  data/examples/SC4001E0-PSG.edf data/examples/SC4001EC-Hypnogram.edf \
  data/examples/SC4292G0-clip.edf data/examples/SC4292G0-clip-expert.json \
  spectrogram_examples/
git diff --cached --name-only
```

The CNN checkpoint contains its saved waveform mean and standard deviation. The ViT head uses the accompanying `preprocessing.json` and its original learning-rate comparison file for provenance. The exported PNGs and their manifest allow upload smoke tests. The full `data/raw/` directory, training caches, and other checkpoints are unnecessary for these defaults.

## Official ViT weights on first use

The first spectrogram score loads Torchvision's `ViT_B_32_Weights.IMAGENET1K_V1` on CPU. With an empty Torch cache, it downloads [vit_b_32-d86f8d99.pth](https://download.pytorch.org/models/vit_b_32-d86f8d99.pth) over HTTPS. The loader checks the download hash and verifies that the loaded backbone matches the saved head. The full official file SHA-256 is `d86f8d99b3c385515d1111e2a55e6f52347e8766bb4f29375eccf89fa6bbadb4`. Keep the 337 MB backbone out of the GitHub payload when the official download is reachable.

To verify a cold start after installing dependencies on a clean machine:

```sh
TORCH_HOME="$(mktemp -d)" python -c 'from scripts.evaluate_vit_final_test import load_inference_model; load_inference_model(); print("Official backbone and saved head verified")'
```

On the deployed site, score `spectrogram_examples/N3_02.png`. The saved manifest expects **N2**. A fresh worker needs outbound access to `download.pytorch.org` and a writable Torch cache. If downloads are unavailable, provision the same official file separately and set `EEG_VIT_WEIGHTS` to its path.

## Bundled examples

With the local recording directory absent, the dropdown lists these recordings when both their EEG and labels are present:

| Example | Saved segment start | Score | Available EEG |
|---|---:|---:|---|
| SC4001E0 | 45,780 s | 3/20 (15%) | Full Fpz-Cz recording and original EDF hypnogram |
| SC4292G0 | 57,900 s | 19/20 (95%) | Exact 10-minute Fpz-Cz crop and 20 expert labels |

The SC4292G0 excerpt preserves the source sample bytes and calibration. Its labels come from `SC4292GC-Hypnogram.edf`, and its timestamps use the original recording offset. The app labels its accuracy as excerpt accuracy. Keep `demo_clips.json` for the saved clip starts. Any additional catalog entry requires its matching PSG and hypnogram in the configured example directory.

The example data come from Kemp et al., Sleep-EDF Database Expanded, version 1.0.0, PhysioNet. [Dataset and attribution](https://physionet.org/content/sleep-edfx/1.0.0/) · [ODC Attribution License 1.0](https://physionet.org/content/sleep-edfx/view-license/1.0.0/).
