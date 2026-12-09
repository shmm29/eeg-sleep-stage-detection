# EEG Sleep Stage Detection

Automate sleep-stage classification from EEG waveforms and spectrograms to reduce manual annotation efforts and facilitate neuroscience and sleep research.

## What it Does

This project classifies 30-second EEG windows into five sleep stages (Wake, N1, N2, N3, and REM) using two machine learning approaches. A custom-trained 1D convolutional neural network (CNN) classifies raw EEG waveforms from a single Fpz-Cz channel, while a frozen ImageNet-pretrained Vision Transformer (ViT-B/32) with a custom-trained linear classification head classifies EEG spectrograms. The interactive Streamlit website allows users to explore built-in EEG examples, compare CNN predictions with expert annotations, visualize EEG waveforms, and upload their own EEG recordings or spectrogram images for sleep-stage classification.

## Quick Start

**Online:** Access the [deployed Streamlit application](https://eeg-sleep-stage-detection.streamlit.app/) directly in your browser. No installation is required. Select **Try an example** to explore the built-in EEG recordings or **Upload your own** to classify an EEG recording or spectrogram image. Sample spectrogram PNGs for uploading are available in `data/spectrogram_examples/`.

**Locally:** Clone the repository, create and activate a Python 3.13 virtual environment, install the dependencies using `python -m pip install -r requirements.txt`, and launch the application with `python -m streamlit run app.py`.

See [SETUP.md](SETUP.md) for detailed installation instructions, model downloads, and troubleshooting.

## Video Links

- Project demo: https://youtu.be/kTr21jnulIk
- Technical walkthrough: https://youtu.be/PCK0PR7UAUQ

Note: The repository was reorganized after the technical walkthrough video was recorded. Data preparation scripts are now located in `data/`, training and evaluation scripts in `src/`, trained models and model-loading utilities in `models/`, and experimental results in `docs/experiments/`.

## Evaluation

Sleep-EDF participants were assigned to disjoint training, validation, and test splits. Both models were evaluated on the original 150-window validation set and the same 150 held-out windows from six test participants. The CNN used its epoch-25 checkpoint, trained on 5,000 windows with batch size 16, and its saved training-set normalization statistics. Its validation accuracy and macro F1 reproduced the previously reported values.

| Model | Split | Accuracy | Macro F1 | Cohen’s κ |
| --- | --- | ---: | ---: | ---: |
| 1D CNN | Validation | 91.33% | 0.8351 | 0.8525 |
| 1D CNN | Held-out test | 88.67% | 0.7649 | 0.7894 |
| Frozen ViT-B/32 + linear head (epoch 45) | Validation | 89.33% | 0.7738 | 0.8120 |
| Frozen ViT-B/32 + linear head (epoch 45) | Held-out test | 88.00% | 0.7199 | 0.7731 |

[CNN metrics](docs/experiments/cnn/cnn_1d_5000_batch_16_evaluation_metrics.csv) · [CNN per-stage results](docs/experiments/cnn/cnn_1d_5000_batch_16_per_stage_metrics.csv) · [CNN confusion matrices](docs/experiments/cnn/cnn_1d_5000_batch_16_confusion_matrix.csv) · [ViT validation comparison](docs/experiments/vit_spectrogram/learning_rate_validation_comparison.csv) · [ViT held-out test metrics](docs/experiments/vit_spectrogram/final_test_metrics.csv) · [Experiment archive](docs/experiments/EXPERIMENT_ARCHIVE.md)

On the held-out test, the CNN classified 133 of 150 windows correctly and the ViT classified 132. The CNN had higher macro F1 (0.7649 vs. 0.7199), with higher recall for N3 (90% vs. 80%) and REM (70% vs. 50%). Both models reached 60% recall on N1, and the CNN predicted REM for four of the ten expert-labeled N1 windows. Wake accounted for 100 of 150 windows, so overall accuracy gives more weight to Wake performance. With six test participants, few examples of some stages, and independent predictions from a single EEG channel, these results give a limited view of performance on difficult stages and transitions.

The website includes five 10-minute EEG excerpts from held-out participants, selected to demonstrate accurate predictions across multiple sleep stages. The website reports accuracy for each excerpt. The held-out test scores above use the original reserved window selection shared by both models. [Demo catalog](data/examples/demo_clips.json)

## Individual Contributions

I completed this project individually, including data preparation, model training and evaluation, and development of the Streamlit app.
