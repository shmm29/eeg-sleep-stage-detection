# Attribution

## Dataset

I used **Sleep-EDF Database Expanded**, version 1.0.0, created by Bob Kemp and distributed by PhysioNet under the Open Data Commons Attribution License v1.0 (ODC-By). The original study is by B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, and J. J. L. Oberyé (2000), “Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG,” *IEEE Transactions on Biomedical Engineering*, 47(9), 1185–1194. [Dataset and DOI](https://physionet.org/content/sleep-edfx/1.0.0/) · [Original study](https://ieeexplore.ieee.org/document/867928/) · [Dataset license](https://physionet.org/content/sleep-edfx/view-license/1.0.0/)

PhysioNet’s platform citation is Pollard et al. (2026), “PhysioNet as a global platform for biomedical research,” *Nature Health*, 1, 792–795. [Platform paper](https://doi.org/10.1038/s44360-026-00096-z)

I paired Fpz-Cz EEG with the expert hypnograms, extracted 30-second windows, and mapped the annotations to Wake, N1, N2, N3, and REM. I used waveforms for the CNN and derived spectrograms for the ViT. I split the data by participant for training, validation, and testing, then compared the final models on the same held-out windows. The website bundles five selected 10-minute EEG excerpts and their expert labels for interactive demonstrations, plus sample spectrogram PNGs derived from Sleep-EDF. The demo excerpt scores are reported separately from the held-out evaluation. [Demo catalog](data/examples/demo_clips.json) · [Spectrogram manifest](data/spectrogram_examples/manifest.csv)

## Pretrained Model

For the final spectrogram model, I used Torchvision’s ViT-B/32 backbone with its ImageNet-1K pretrained weights (`ViT_B_32_Weights.IMAGENET1K_V1`). I kept the backbone frozen and trained a separate linear head on Sleep-EDF embeddings to predict the five sleep stages. The Vision Transformer architecture comes from Dosovitskiy et al. (ICLR 2021). I developed the 1D CNN for this project and trained it from scratch on the EEG waveforms. [Torchvision ViT-B/32](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.vit_b_32.html) · [Original ViT paper](https://arxiv.org/abs/2010.11929)

## Libraries and External Resources

- MNE-Python reads EDF recordings and expert annotations. NumPy handles waveform and feature arrays, and SciPy computes spectrograms and Welch power spectra. [MNE-Python](https://mne.tools/) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/)
- PyTorch defines, trains, and runs the models, and Torchvision supplies the pretrained ViT. Scikit-learn provides the logistic regression baseline and evaluation metrics. Joblib saves the fitted baseline. [PyTorch](https://pytorch.org/) · [Torchvision](https://docs.pytorch.org/vision/0.22/) · [scikit-learn](https://scikit-learn.org/) · [Joblib](https://joblib.readthedocs.io/)
- Streamlit provides the web interface. Altair draws interactive timelines and waveform charts, Matplotlib produces spectrogram displays and evaluation plots, and Pillow reads and writes spectrogram PNGs. [Streamlit](https://docs.streamlit.io/) · [Altair](https://altair-viz.github.io/) · [Matplotlib](https://matplotlib.org/) · [Pillow](https://pillow.readthedocs.io/)
- The Torchvision model API provides the official weights used in the ViT pipeline, and the Streamlit Community Cloud guide is referenced in the project’s deployment instructions. [Torchvision model documentation](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.vit_b_32.html) · [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Project deployment notes](docs/DEPLOYMENT.md)

## AI-Assisted Development

I used [OpenAI Codex](https://openai.com/codex/) and [ChatGPT](https://chatgpt.com/) for coding assistance, debugging, technical explanations, and implementing experiments. AI also assisted with the development and deployment of the Streamlit application based on my design and functionality requirements.

I directed the overall project development and made the decisions regarding model architecture, training configurations, and experimental design. These included architecture modifications, training dataset sizes, sampling strategies, and hyperparameter adjustments such as batch size, learning rate, optimizer, and class weights. I designed the comparative experiments, selected the evaluation metrics, interpreted the results, and identified areas for improvement to guide subsequent experiments. I also selected the final models based on their performance and determined the website’s functionality, interface layout, and visualizations.
