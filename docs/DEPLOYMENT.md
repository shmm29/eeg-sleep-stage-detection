# Streamlit Community Cloud

In [Create app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), choose the GitHub repository and branch containing this project, set the main file path to `app.py`, and select **Python 3.13** in Advanced settings. Leave Secrets empty and model/example path overrides unset for the packaged defaults. The root `requirements.txt` installs CPU PyTorch and Torchvision on Linux. The Mac-only `.venv/streamlit-native` path is unnecessary on Community Cloud.

## Deployment files

Keep `app.py`, `requirements.txt`, and `.streamlit/config.toml` in their current locations. Include the Python modules under `src/`, `data/`, and `models/`, along with these runtime assets.

- `models/cnn_1d_5000_batch_16.pt` contains the CNN weights and waveform normalization statistics.
- `models/vit_spectrogram/linear_head.pt` and `models/vit_spectrogram/preprocessing.json` contain the ViT head and its preprocessing settings.
- `docs/experiments/vit_spectrogram/learning_rate_validation_comparison.csv` is read by the ViT loader to verify the saved head.
- `data/participant_splits.csv` and `data/examples/` supply the bundled EEG examples and their held-out participant assignments.
- `data/spectrogram_examples/` provides PNG uploads and their expected predictions for smoke tests.

## Official ViT weights on first use

The first spectrogram score loads Torchvision's `ViT_B_32_Weights.IMAGENET1K_V1` on CPU. With an empty Torch cache, it downloads [vit_b_32-d86f8d99.pth](https://download.pytorch.org/models/vit_b_32-d86f8d99.pth) over HTTPS. The loader checks the download hash and verifies that the loaded backbone matches the saved head. The full official file SHA-256 is `d86f8d99b3c385515d1111e2a55e6f52347e8766bb4f29375eccf89fa6bbadb4`. Keep the 337 MB backbone out of the GitHub payload when the official download is reachable.

To verify a cold start after installing dependencies on a clean machine:

```sh
TORCH_HOME="$(mktemp -d)" python -c 'from models.vit_loader import load_inference_model; load_inference_model(); print("Official backbone and saved head verified")'
```

On the deployed site, score `data/spectrogram_examples/N3_02.png`. The saved manifest expects **N2**. A fresh worker needs outbound access to `download.pytorch.org` and a writable Torch cache. If downloads are unavailable, provision the same official file separately and set `EEG_VIT_WEIGHTS` to its path.

## Bundled examples

The app lists the five 10-minute Fpz-Cz excerpts with matching expert-label JSON files in the saved catalog. Each excerpt contains 20 scored windows. The timestamps shown in the app use the offsets from the original recordings.

| Example | Saved segment start | CNN score |
|---|---:|---:|
| SC4362F0 (default) | 50,520 s | 20/20 |
| SC4001E0 | 42,330 s | 20/20 |
| SC4032E0 | 47,670 s | 20/20 |
| SC4072E0 | 52,800 s | 20/20 |
| SC4292G0 | 57,900 s | 19/20 |

[Bundled example catalog](../data/examples/demo_clips.json)

## Troubleshoot a missing participant split file

If **Try an example** reports a missing `participant_splits.csv` at the checkout root, the running code is using the path from before the reorganization. Check that the deployment targets the branch containing the reorganized project and uses `app.py` as its entry point. Confirm that the deployed revision includes `data/participant_splits.csv`. Reboot the app after confirming the branch and revision, then open **Try an example** and score the default recording.

The example data come from Kemp et al., Sleep-EDF Database Expanded, version 1.0.0, PhysioNet. [Dataset and attribution](https://physionet.org/content/sleep-edfx/1.0.0/) · [ODC Attribution License 1.0](https://physionet.org/content/sleep-edfx/view-license/1.0.0/).
