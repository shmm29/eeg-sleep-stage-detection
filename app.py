"""Local Streamlit viewer for raw EEG and spectrogram sleep-stage inference."""

import atexit
import csv
from io import BytesIO
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import altair as alt
from matplotlib.figure import Figure
import mne
import numpy as np
import streamlit as st

from scripts.check_recording import CHANNEL, RAW_DIR, recording_pairs, scored_windows
from scripts.spectrogram_png import read_spectrogram_png
from scripts.train_bandpower import ASSIGNMENTS, ROOT, SAMPLE_RATE, STAGES, WINDOW_SAMPLES

CNN_LABEL = "1D CNN · 5,000 training windows · batch-16 SGD · REM weight 1.25 · epoch 25"
CNN_VALIDATION = "CNN validation (150 windows) · 91.3% accuracy · 0.8351 macro F1"
VIT_LABEL = "Frozen ViT-B/32 · unweighted head · epoch 45"
VIT_TEST = "Frozen ViT held-out test (150 windows) · 88.0% accuracy · 0.720 macro F1"
HYPNOGRAM_MESSAGE = "This hypnogram contains expert labels. Upload the matching -PSG.edf recording."
STAGE_COLORS = {
    "Wake": "#A64B16",
    "N1": "#6849A5",
    "N2": "#215FA1",
    "N3": "#216858",
    "REM": "#9F305D",
}
SETTINGS_PATH = ROOT / "vit_spectrogram" / "preprocessing.json"
BUNDLED_EDF = ROOT / "data" / "examples" / "SC4001E0-PSG.edf"
BUNDLED_HYPNOGRAM = BUNDLED_EDF.with_name("SC4001EC-Hypnogram.edf")
BUNDLED_CLIP = BUNDLED_EDF.with_name("SC4292G0-clip.edf")
BUNDLED_CLIP_EXPERT = BUNDLED_CLIP.with_name("SC4292G0-clip-expert.json")
DEMO_CLIP_CATALOG = BUNDLED_EDF.with_name("demo_clips.json")
DEMO_RECORDINGS = ("SC4001E0-PSG.edf", "SC4081E0-PSG.edf")
PAGES = ("Overview", "Try an example", "Upload your own")
THEME_CSS = """
<style>
  .stMainBlockContainer { max-width: 100rem; padding: 2.45rem clamp(1rem, 3vw, 3rem) 3rem; }
  .st-key-top-nav { border-bottom: 1px solid #DED9D0; padding: 0 0 0.55rem; }
  .st-key-top-nav .app-name { color: #252C35; font-weight: 710; letter-spacing: -0.025em; }
  .st-key-top-nav .stButton button {
    background: transparent; color: #4A4037; border: 0; border-bottom: 2px solid transparent;
    border-radius: 0; min-height: 2.65rem; padding: 0.35rem 0.5rem; font-weight: 600;
  }
  .st-key-top-nav .stButton button:hover { color: #99431F; background: #F6EADC; }
  .st-key-top-nav .stButton button[data-testid="stBaseButton-primary"] {
    color: #99431F; border-bottom-color: #99431F; background: #F4E5D6;
  }
  [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
    background-color: #F9EADF !important;
    border-left: 3px solid #C88960 !important;
    border-radius: 0.5rem;
  }
  [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]),
  [data-testid="stAlertContentInfo"] :is(p, a, li, strong) { color: #713B24 !important; }
  .st-key-overview {
    width: min(100%, 50rem); margin-inline: auto;
    padding-block: clamp(2.9rem, 9vh, 6.25rem) clamp(1.7rem, 5vh, 3.2rem);
  }
  .st-key-overview :is(h1, [data-testid="stMarkdownContainer"] > p) { text-align: center; }
  .st-key-overview h1 { font-size: clamp(2.2rem, 5vw, 4.15rem); }
  .st-key-overview-actions { width: min(100%, 28rem); margin: 0.5rem auto 0; }
  .stMainBlockContainer h1 { font-weight: 740; letter-spacing: -0.045em; line-height: 1.1; }
  .stMainBlockContainer h2, .stMainBlockContainer h3 {
    font-weight: 680; letter-spacing: -0.025em;
  }
  .st-key-workflow-eeg, .st-key-workflow-image, .st-key-example-controls,
  .st-key-example-result, .st-key-example-performance, .st-key-edf-result, .st-key-vit-result,
  .st-key-edf-card, .st-key-png-card {
    background: #FFFFFF;
    border: 1px solid #DED9D0;
    border-radius: 0.75rem;
    padding: clamp(1rem, 2vw, 1.6rem);
  }
  .st-key-upload-cards [data-testid="stColumn"] > [data-testid="stVerticalBlock"] { height: 100%; }
  .st-key-upload-cards :is(.st-key-edf-card, .st-key-png-card) { flex: 1; }
  @media (min-width: 761px) {
    .st-key-upload-cards :is(.st-key-edf-instructions, .st-key-png-instructions) { min-height: 6rem; }
  }
  @media (min-width: 761px) and (max-width: 1050px) {
    .st-key-upload-cards :is(.st-key-edf-instructions, .st-key-png-instructions) { min-height: 8rem; }
  }
  .st-key-window-detail, .st-key-vit-stage {
    background: #F7F3EA;
    border: 1px solid #E5DED1;
    border-radius: 0.55rem;
    padding: 0.9rem;
  }
  [data-testid="stFileUploaderDropzone"] { border: 1px dashed #B8A48C; }
  .stButton button:focus-visible { outline: 3px solid #773517; outline-offset: 3px; }
  .stage-badge {
    display: inline-block; color: #FFFFFF; border-radius: 999px;
    padding: 0.16rem 0.68rem; font-weight: 700; margin-left: 0.28rem;
  }
  @media (max-width: 760px) {
    .stMainBlockContainer { padding: 2.7rem 0.85rem 2rem; }
    .st-key-top-nav [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.25rem; }
    .st-key-top-nav [data-testid="stColumn"] { flex: 1 1 30%; min-width: 0; }
    .st-key-top-nav [data-testid="stColumn"]:first-child { flex-basis: 100%; }
    .st-key-overview-actions [data-testid="stColumn"] { flex: 1 1 45%; min-width: 0; }
    :is(.st-key-detail-layout, .st-key-vit-layout, .st-key-home-workflows, .st-key-upload-cards, .st-key-performance-detail, .st-key-demo-timelines)
      [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    :is(.st-key-detail-layout, .st-key-vit-layout, .st-key-home-workflows, .st-key-upload-cards, .st-key-performance-detail, .st-key-demo-timelines)
      [data-testid="stColumn"] { flex: 1 1 100%; min-width: 0; }
  }
</style>
"""


def configured_path(name, default=None):
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def cnn_model_label():
    if configured_path("EEG_CNN_CHECKPOINT") is not None:
        return "1D CNN · configured SGD checkpoint · REM weight 1.25"
    return CNN_LABEL


def show_cnn_validation():
    if configured_path("EEG_CNN_CHECKPOINT") is None:
        st.caption(CNN_VALIDATION)


class CpuModel:
    """A cached worker retains the loaded model across Streamlit reruns."""

    def __init__(self, kind, *paths):
        self.lock = Lock()
        self.process = subprocess.Popen(
            [
                sys.executable, "-m", "scripts.vit_app_worker", kind,
                *(str(path.resolve()) if path else "" for path in paths),
            ],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            self._receive()
        except Exception:
            self.close()
            raise
        atexit.register(self.close)

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("The CPU inference worker stopped. Check the server log.")
        message = json.loads(line)
        if "error" in message:
            raise RuntimeError(message["error"])
        return message

    def predict_file(self, path, progress=None):
        with self.lock:
            self.process.stdin.write(json.dumps({"input": str(path)}) + "\n")
            self.process.stdin.flush()
            while True:
                message = self._receive()
                if "predictions" in message:
                    return message["predictions"]
                if progress is not None:
                    progress(*message["progress"])

    def predict(self, eeg, progress=None):
        with TemporaryDirectory(prefix="eeg-windows-") as directory:
            path = Path(directory) / "eeg.npy"
            np.save(path, eeg, allow_pickle=False)
            return self.predict_file(path, progress)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()


@st.cache_resource
def model_for_paths(kind, *paths):
    return CpuModel(kind, *paths)


def open_edf(path):
    try:
        raw = mne.io.read_raw_edf(path, include=[CHANNEL], verbose="ERROR")
    except Exception as error:
        try:
            header = mne.io.read_raw_edf(path, verbose="ERROR")
        except Exception:
            header = None
        if header is not None and CHANNEL not in header.ch_names:
            raise ValueError(f"The EDF must contain the {CHANNEL} channel.") from error
        raise ValueError(f"Could not read the EDF recording. {error}") from error
    if CHANNEL not in raw.ch_names:
        raise ValueError(f"The EDF must contain the {CHANNEL} channel.")
    if raw.info["sfreq"] != SAMPLE_RATE:
        raise ValueError(f"{CHANNEL} must be sampled at 100 Hz. This channel is {raw.info['sfreq']:g} Hz.")
    if raw.n_times < WINDOW_SAMPLES:
        raise ValueError("The recording is too short. It must contain at least 30 seconds of EEG.")
    return raw


def example_files():
    with ASSIGNMENTS.open(newline="", encoding="utf-8") as source:
        held_out = {
            row["participant_id"] for row in csv.DictReader(source) if row["split"] == "test"
        }
    raw_dir = configured_path("EEG_RAW_DIR", RAW_DIR)
    path = configured_path("EEG_EXAMPLE_EDF")
    hypnogram = configured_path("EEG_EXAMPLE_HYPNOGRAM")
    if path is not None:
        if not path.is_file():
            raise ValueError("The configured example EDF file is unavailable.")
        if path.name[:5] not in held_out:
            raise ValueError("The example EDF must belong to a participant in the saved test split.")
        if hypnogram is None:
            pair_key = path.name.removesuffix("-PSG.edf")[:-1]
            matches = sorted(path.parent.glob(f"{pair_key}*-Hypnogram.edf"))
            if len(matches) == 1:
                hypnogram = matches[0]
        return {path.name: (path, hypnogram)}

    pairs = {
        psg: annotations for participant, _, psg, annotations in recording_pairs(raw_dir)
        if participant in held_out
    }
    names = sorted(raw_dir.rglob("*-PSG.edf"), key=lambda file: (file.name not in DEMO_RECORDINGS, file))
    examples = {
        psg.relative_to(raw_dir).as_posix(): (psg, hypnogram or pairs.get(psg))
        for psg in names if psg.name[:5] in held_out
    }
    for name, psg, annotations in (
        (BUNDLED_EDF.name, BUNDLED_EDF, BUNDLED_HYPNOGRAM),
        ("SC4292G0-PSG.edf", BUNDLED_CLIP, BUNDLED_CLIP_EXPERT),
    ):
        if psg.is_file() and annotations.is_file() and name[:5] in held_out:
            local = examples.get(name)
            if local is None or local[1] is None or not local[1].is_file():
                examples[name] = (psg, annotations)
    return examples


def bundled_clip_recording(path, expert_path, saved_clip):
    raw = open_edf(path)
    metadata = json.loads(expert_path.read_text(encoding="utf-8"))
    stages = metadata["expert_stages"]
    offset = metadata["recording_start_seconds"]
    if (
        saved_clip is None or metadata["recording_id"] != saved_clip["recording_id"]
        or offset != saved_clip["start_seconds"] or len(stages) != saved_clip["windows"]
        or raw.n_times != len(stages) * WINDOW_SAMPLES or any(stage not in STAGES for stage in stages)
    ):
        raise ValueError("The bundled clip and its expert annotations do not match the saved demo.")
    expert = {index * WINDOW_SAMPLES: stage for index, stage in enumerate(stages)}
    return raw, metadata["source_psg"], expert, offset


def example_recording(path, hypnogram):
    raw = open_edf(path)
    expert = {}
    note = None
    if hypnogram is not None:
        try:
            raw.set_annotations(mne.read_annotations(hypnogram))
            expert = {window.start_sample: window.stage for window in scored_windows(raw)}
        except (OSError, RuntimeError, ValueError):
            note = "The expert annotation file could not be read or aligned."
    explicit_start = os.environ.get("EEG_EXAMPLE_START_SECONDS")
    if explicit_start is None:
        first_sleep = next((start for start, stage in expert.items() if stage != "Wake"), 0)
        start = max(0, first_sleep - 4 * WINDOW_SAMPLES)
    else:
        seconds = float(explicit_start)
        sample = seconds * SAMPLE_RATE
        if not np.isfinite(sample) or sample < 0 or abs(sample - round(sample)) > 1e-6:
            raise ValueError("The example start must be a nonnegative time on the 100 Hz sample grid.")
        start = round(seconds * SAMPLE_RATE)
    windows = int(os.environ.get("EEG_EXAMPLE_WINDOWS", "20"))
    if windows <= 0:
        raise ValueError("The example window count must be positive.")
    return raw, path.name, start, windows, expert, note


def score_recording(raw, model, *, start=0, limit=None, expert=None, progress=None):
    count = (raw.n_times - start) // WINDOW_SAMPLES
    if limit is not None:
        count = min(count, limit)
    if count <= 0:
        raise ValueError("There is no complete 30-second window at the requested start.")
    stop = start + count * WINDOW_SAMPLES
    eeg = raw.get_data(start=start, stop=stop)[0].reshape(count, WINDOW_SAMPLES)
    predictions = model.predict(eeg, progress)
    rows = []
    for index, prediction in enumerate(predictions):
        sample = start + index * WINDOW_SAMPLES
        rows.append({
            "start": sample / SAMPLE_RATE, "end": (sample + WINDOW_SAMPLES) / SAMPLE_RATE,
            "predicted": STAGES[prediction], "expert": (expert or {}).get(sample),
        })
    return rows, eeg.astype(np.float32)


def elapsed(seconds):
    hours, remainder = divmod(float(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    suffix = f"{secs:05.2f}" if not secs.is_integer() else f"{int(secs):02d}"
    return f"{int(hours):02d}:{int(minutes):02d}:{suffix}"


def timeline(rows, *, side_by_side=False):
    data = []
    for row in rows:
        for source in ("predicted", "expert"):
            stage = row[source]
            if stage is not None:
                data.append({
                    "start": row["start"], "end": row["end"],
                    "stage": stage, "source": source.title(), "time": elapsed(row["start"]),
                })
    scale = (
        alt.Scale(domain=[rows[0]["start"], rows[-1]["end"]], nice=False, zero=False)
        if side_by_side else alt.Scale(zero=False)
    )
    chart = alt.Chart(alt.Data(values=data)).mark_bar(size=22).encode(
        x=alt.X("start:Q", title="Seconds from recording start", scale=scale),
        x2="end:Q",
        y=alt.Y("source:N", title=None, sort=["Predicted", "Expert"]),
        color=alt.Color("stage:N", title="Sleep stage",
                        scale=alt.Scale(domain=list(STAGES), range=[STAGE_COLORS[stage] for stage in STAGES])),
        tooltip=[
            alt.Tooltip("source:N", title="Timeline"),
            alt.Tooltip("stage:N", title="Stage"),
            alt.Tooltip("time:N", title="Window start"),
        ],
    )
    if side_by_side:
        with st.container(key="demo-timelines"):
            predicted, expert = st.columns(2, gap="medium")
            for column, source in ((predicted, "Predicted"), (expert, "Expert")):
                with column:
                    st.markdown(f"**{source} timeline**")
                    lane = chart.transform_filter(alt.datum.source == source).encode(
                        y=alt.Y("source:N", axis=None, scale=alt.Scale(domain=[source])),
                    )
                    st.altair_chart(lane.properties(height=45), use_container_width=True)
                    if source == "Expert" and not any(row["expert"] is not None for row in rows):
                        st.caption("No aligned expert labels in this segment.")
    else:
        st.altair_chart(chart.properties(height=105).interactive(bind_x=True, bind_y=False),
                        use_container_width=True)


def stage_badge(label, stage):
    if stage is None:
        st.markdown(f"**{label}** · Unavailable")
        return
    st.markdown(
        f'<strong>{label}</strong> <span class="stage-badge" '
        f'style="background-color:{STAGE_COLORS[stage]}">{stage}</span>',
        unsafe_allow_html=True,
    )


def show_result(result, *, clip=False):
    rows, eeg, name = result["rows"], result["eeg"], result["name"]
    st.subheader("Selected clip" if clip else "Sleep-stage timeline")
    st.caption(f"{name} · {cnn_model_label()}")
    windows, duration, channel = st.columns(3)
    windows.metric("Scored windows", len(rows))
    duration.metric("Scored duration", f"{len(rows) / 2:g} min")
    if clip:
        metrics = example_performance(rows)
        display = (
            f"{metrics['correct']}/{metrics['total']} windows ({metrics['accuracy']:.1%})"
            if metrics else "Unavailable (0 aligned windows)"
        )
        channel.metric("Selected-clip accuracy", display)
    else:
        channel.metric("EEG channel", "Fpz-Cz")
    timeline(rows, side_by_side=clip)
    options = {
        f"{elapsed(row['start'])} · {row['predicted']}": index
        for index, row in enumerate(rows)
    }
    selected = st.selectbox(
        "Inspect a window", options=list(options),
        key=f"inspect_{result['source']}",
    )
    index = options[selected]
    row = rows[index]
    waveform = [
        {"seconds": position / SAMPLE_RATE, "amplitude": float(volts) * 1e6}
        for position, volts in enumerate(eeg[index])
    ]
    with st.container(key="detail-layout"):
        chart, details = st.columns([3.5, 1.35], gap="medium")
        with chart:
            st.markdown("**EEG waveform**")
            st.altair_chart(
                alt.Chart(alt.Data(values=waveform)).mark_line(color="#99431F", strokeWidth=1.2).encode(
                    x=alt.X("seconds:Q", title="Seconds within window"),
                    y=alt.Y("amplitude:Q", title="EEG Fpz-Cz (µV)"),
                    tooltip=[alt.Tooltip("seconds:Q", format=".2f"), alt.Tooltip("amplitude:Q", format=".2f")],
                ).properties(height=280).interactive(bind_x=True, bind_y=False),
                use_container_width=True,
            )
        with details:
            with st.container(key="window-detail"):
                st.markdown(f"**Window start (HH:MM:SS from recording start)**  \n{elapsed(row['start'])}")
                stage_badge("Predicted stage", row["predicted"])
                if any(item["expert"] is not None for item in rows):
                    stage_badge("Expert stage", row["expert"])


def open_uploaded_edf(path, original_name):
    if original_name.casefold().endswith("-hypnogram.edf"):
        raise ValueError(HYPNOGRAM_MESSAGE)
    try:
        return open_edf(path)
    except ValueError as error:
        if "must contain" in str(error) or "Could not read" in str(error):
            try:
                annotations = mne.read_annotations(path)
            except (OSError, RuntimeError, ValueError, IndexError):
                annotations = None
            if annotations is not None and any(label.startswith("Sleep stage ") for label in annotations.description):
                raise ValueError(HYPNOGRAM_MESSAGE) from error
        raise


def run_cnn(raw, name, source, *, start=0, limit=None, expert=None, note=None):
    with st.spinner("Loading the 1D CNN on CPU…"):
        model = model_for_paths("cnn", configured_path("EEG_CNN_CHECKPOINT"))
    bar = st.progress(0, text="Preparing raw EEG windows…")

    def update(done, total):
        bar.progress(done / total, text=f"Scoring EEG windows · {done} of {total}")

    try:
        rows, eeg = score_recording(raw, model, start=start, limit=limit, expert=expert, progress=update)
        return {"source": source, "rows": rows, "eeg": eeg, "name": name, "note": note}
    finally:
        bar.empty()


def current_cnn(key, source):
    result = st.session_state.get(key)
    return result if result is not None and result["source"] == source else None


def example_controls():
    st.subheader("Recording")
    reminder = st.empty()
    try:
        examples = example_files()
        if not examples:
            reminder.info("No local Sleep-EDF examples were found for the saved test participants.")
            return
        saved_clips = {
            clip["recording_id"]: clip
            for clip in json.loads(DEMO_CLIP_CATALOG.read_text(encoding="utf-8"))["clips"]
        }
        available = {
            name: files for name, files in examples.items()
            if Path(name).name.removesuffix("-PSG.edf") in saved_clips
            and files[0].is_file() and files[1] is not None and files[1].is_file()
        }
        if available:
            examples = available
        elif configured_path("EEG_EXAMPLE_EDF") is None:
            reminder.info("No saved demo has both an EEG recording and expert labels available.")
            return
        st.caption("These clips were selected to illustrate a range of model performance. Scores apply to the selected clips.")
        name = st.selectbox("Example recording", list(examples))
        path, hypnogram = examples[name]
        saved_clip = saved_clips.get(Path(name).name.removesuffix("-PSG.edf"))
        source = ("example", name)
        if st.button("Score example", type="primary", use_container_width=True):
            st.session_state.pop("example_result", None)
            if hypnogram == BUNDLED_CLIP_EXPERT:
                raw, filename, expert, offset = bundled_clip_recording(path, hypnogram, saved_clip)
                result = run_cnn(raw, filename, source, expert=expert)
                for row in result["rows"]:
                    row["start"] += offset
                    row["end"] += offset
                result.update(clip_size=saved_clip["windows"], default_clip_start=0,
                              saved_demo=True, excerpt=True)
            else:
                raw, filename, start, limit, expert, note = example_recording(path, hypnogram)
                result = run_cnn(raw, filename, source, start=start % WINDOW_SAMPLES, expert=expert, note=note)
            if saved_clip is not None and not result.get("excerpt"):
                rows = result["rows"]
                first = next((i for i, row in enumerate(rows) if row["start"] == saved_clip["start_seconds"]), None)
                size = saved_clip["windows"]
                if first is None or len(rows[first:first + size]) != size or any(
                    row["expert"] is None for row in rows[first:first + size]
                ):
                    raise ValueError("The saved demo clip could not be aligned to this recording’s expert labels.")
                result.update(clip_size=size, default_clip_start=first, saved_demo=True)
            elif saved_clip is None:
                result["clip_size"] = min(limit, len(result["rows"]))
                last_start = len(result["rows"]) - result["clip_size"]
                if os.environ.get("EEG_EXAMPLE_START_SECONDS") is not None:
                    result["default_clip_start"] = min(start // WINDOW_SAMPLES, last_start)
                else:
                    result["default_clip_start"] = representative_clip_start(result["rows"], result["clip_size"])
            st.session_state.pop(f"example_clip_{name}", None)
            st.session_state["example_result"] = result
        result = current_cnn("example_result", source)
        if result is None:
            reminder.info("Choose a recording and select Score example.")
        return result
    except Exception as error:
        st.error(str(error) or "The example recording could not be scored.")


def edf_card():
    with st.container(key="edf-card"):
        st.subheader("EEG recording (.edf)")
        st.caption(cnn_model_label())
        show_cnn_validation()
        with st.container(key="edf-instructions"):
            st.write("Upload the **-PSG.edf** recording with EEG Fpz-Cz sampled at 100 Hz.")
        upload = st.file_uploader("EDF recording", type=["edf"], key="psg_upload")
        source = ("edf", upload.file_id) if upload is not None else ("edf",)
        hypnogram = upload is not None and upload.name.casefold().endswith("-hypnogram.edf")
        if hypnogram:
            st.error(HYPNOGRAM_MESSAGE)
        if st.button("Score EEG recording", type="primary", disabled=upload is None or hypnogram,
                     use_container_width=True):
            st.session_state.pop("edf_result", None)
            try:
                with TemporaryDirectory(prefix="eeg-edf-") as directory:
                    path = Path(directory) / "upload.edf"
                    path.write_bytes(upload.getbuffer())
                    raw = open_uploaded_edf(path, upload.name)
                    st.session_state["edf_result"] = run_cnn(raw, upload.name, source)
            except Exception as error:
                st.error(str(error) or "The recording could not be scored.")
        return current_cnn("edf_result", source)


def spectrogram_figure(gray, settings):
    """Plot the original first row at the bottom without changing the pixels."""
    rate = settings["sample_rate_hz"]
    segment_seconds = settings["segment_samples"] / rate
    hop_seconds = (settings["segment_samples"] - settings["overlap_samples"]) / rate
    window_seconds = settings["samples_per_window"] / rate
    frequency_step = rate / settings["segment_samples"]
    low, high = settings["frequency_hz_inclusive"]
    first_center = segment_seconds / 2
    last_center = first_center + (
        (settings["samples_per_window"] - settings["segment_samples"])
        // (settings["segment_samples"] - settings["overlap_samples"])
    ) * hop_seconds
    figure = Figure(figsize=(11, 3.4), layout="constrained", facecolor="white")
    axis = figure.subplots()
    axis.set_facecolor("#FFF8ED")
    heatmap = axis.imshow(
        gray, origin="lower", aspect="auto", cmap="inferno", interpolation="nearest",
        extent=(first_center - hop_seconds / 2, last_center + hop_seconds / 2,
                low - frequency_step / 2, high + frequency_step / 2),
        vmin=0, vmax=1,
    )
    axis.set(xlim=(0, window_seconds), xlabel="Time (s)", ylabel="Frequency (Hz)")
    axis.set_yticks([low, 10, 20, 30, 40, high])
    figure.colorbar(heatmap, ax=axis, label="Scaled log power", pad=0.025)
    return figure


def png_card():
    with st.container(key="png-card"):
        st.subheader("Spectrogram image (.png)")
        st.caption(VIT_LABEL)
        st.caption(VIT_TEST)
        with st.container(key="png-instructions"):
            st.write(
                "Upload a model-ready grayscale spectrogram for one 30-second window. "
                "Use 29 × 90 pixels (time × frequency) or its 224 × 224 resized equivalent. "
                "Time increases left to right and frequency increases top to bottom. "
                "Use the saved log-power intensity scale and omit axes, labels, and color bars."
            )
        upload = st.file_uploader("Spectrogram PNG", type=["png"], key="spectrogram_upload")
        source = ("png", upload.file_id) if upload is not None else ("png",)
        gray = None
        if upload is not None:
            try:
                gray = read_spectrogram_png(BytesIO(upload.getvalue()))
                settings_path = configured_path("EEG_VIT_PREPROCESSING", SETTINGS_PATH)
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError, TypeError) as error:
                st.error(str(error))
                gray = None
        if st.button("Score spectrogram", type="primary", disabled=gray is None, use_container_width=True):
            st.session_state.pop("png_result", None)
            try:
                with TemporaryDirectory(prefix="eeg-png-") as directory:
                    path = Path(directory) / "upload.png"
                    path.write_bytes(upload.getbuffer())
                    with st.spinner("Scoring the spectrogram with frozen ViT on CPU…"):
                        model = model_for_paths(
                            "vit", configured_path("EEG_VIT_HEAD"),
                            configured_path("EEG_VIT_PREPROCESSING"), configured_path("EEG_VIT_WEIGHTS"),
                        )
                        prediction, = model.predict_file(path)
                st.session_state["png_result"] = (source, STAGES[prediction])
            except Exception as error:
                st.error(str(error) or "The spectrogram could not be scored.")
        result = st.session_state.get("png_result")
        if result is not None and result[0] == source and gray is not None:
            return gray, settings, result[1], upload.name


def navigate(page):
    st.session_state["workspace"] = page


def navigation_bar(page):
    with st.container(key="top-nav"):
        brand, *links = st.columns([3.4, 1, 1.2, 1.2], gap="small", vertical_alignment="center")
        brand.markdown('<div class="app-name">EEG Sleep Stage Detection</div>', unsafe_allow_html=True)
        for column, label in zip(links, PAGES):
            column.button(
                label, key=f"nav_{label}", type="primary" if label == page else "secondary",
                on_click=navigate, args=(label,), use_container_width=True,
            )


def overview():
    with st.container(key="overview"):
        st.title("EEG Sleep Stage Detection")
        st.write("Inspect sleep stages in raw EEG recordings or classify a single spectrogram.")
        with st.container(key="overview-actions"):
            left, right = st.columns(2)
            left.button("Try an example", key="home_example", type="primary", on_click=navigate,
                        args=("Try an example",), use_container_width=True)
            right.button("Upload your own", key="home_upload", on_click=navigate,
                         args=("Upload your own",), use_container_width=True)

    with st.container(key="home-workflows"):
        left, right = st.columns(2, gap="medium")
        with left, st.container(key="workflow-eeg"):
            st.subheader("EEG recordings")
            st.caption(cnn_model_label())
            show_cnn_validation()
            st.write("Score complete 30-second windows from 100 Hz Fpz-Cz EEG. Inspect predictions and expert labels on the example recordings.")
        with right, st.container(key="workflow-image"):
            st.subheader("Spectrogram images")
            st.caption(VIT_LABEL)
            st.caption(VIT_TEST)
            st.write("Classify one grayscale spectrogram. Inspect the predicted stage alongside the time–frequency heatmap.")


def render_cnn(result, key):
    with st.container(key=key):
        if result["note"]:
            st.info(result["note"])
        show_result(result)


def example_performance(rows):
    """Score only windows carrying an expert stage for the same interval."""
    matrix = np.zeros((len(STAGES), len(STAGES)), dtype=int)
    indices = {stage: index for index, stage in enumerate(STAGES)}
    for row in rows:
        if row["expert"] is not None:
            matrix[indices[row["expert"]], indices[row["predicted"]]] += 1
    total = int(matrix.sum())
    if not total:
        return None
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(correct, predicted, out=np.zeros(len(STAGES)), where=predicted > 0)
    recall = np.divide(correct, support, out=np.zeros(len(STAGES)), where=support > 0)
    f1 = np.divide(2 * correct, support + predicted, out=np.zeros(len(STAGES)), where=support + predicted > 0)
    correct_count = int(correct.sum())
    accuracy = correct_count / total
    expected_agreement = float(np.dot(support, predicted)) / total**2
    kappa = (accuracy - expected_agreement) / (1 - expected_agreement) if expected_agreement < 1 else None
    return {
        "matrix": matrix,
        "total": total,
        "correct": correct_count,
        "accuracy": accuracy,
        "balanced_accuracy": recall[support > 0].mean(),
        "kappa": kappa,
        "per_stage": [
            {"Stage": stage, "Expert windows": int(n), "Precision": f"{p:.1%}",
             "Recall": f"{r:.1%}", "F1": f"{f:.1%}"}
            for stage, n, p, r, f in zip(STAGES, support, precision, recall, f1)
        ],
    }


def confusion_chart(matrix):
    cells = [
        {"expert": expert, "predicted": predicted, "count": int(matrix[row, column])}
        for row, expert in enumerate(STAGES) for column, predicted in enumerate(STAGES)
    ]
    chart = alt.Chart(alt.Data(values=cells)).encode(
        x=alt.X("predicted:N", title="Predicted stage", sort=list(STAGES), axis=alt.Axis(labelAngle=0)),
        y=alt.Y("expert:N", title="Expert stage", sort=list(STAGES)),
        tooltip=["expert:N", "predicted:N", "count:Q"],
    )
    colors = chart.mark_rect().encode(
        color=alt.Color("count:Q", title="Windows", scale=alt.Scale(range=["#FFF5E8", "#99431F"])),
    )
    counts = chart.mark_text().encode(
        text="count:Q",
        color=alt.condition(alt.datum.count > int(matrix.max()) / 2, alt.value("white"), alt.value("#252C35")),
    )
    return (colors + counts).properties(height=230)


def render_example_performance(rows, *, excerpt=False):
    with st.container(key="example-performance"):
        st.subheader("Demo performance · Bundled excerpt" if excerpt else "Demo performance · Full recording")
        metrics = example_performance(rows)
        if metrics is None:
            st.info("This recording has no expert stages aligned to its scored windows. Performance metrics are unavailable.")
        else:
            scope = "excerpt" if excerpt else "recording"
            st.caption(f"{metrics['total']:,} of {len(rows):,} {scope} windows have an aligned expert stage.")
            accuracy, balanced, kappa = st.columns(3)
            accuracy.metric("Excerpt accuracy" if excerpt else "Full-recording accuracy", f"{metrics['accuracy']:.2%}")
            balanced.metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.2%}")
            agreement = metrics["kappa"]
            kappa.metric("Cohen’s κ", "Unavailable" if agreement is None else f"{agreement:.3f}")
            st.caption("Balanced accuracy averages recall over stages present in the expert labels.")
            with st.container(key="performance-detail"):
                left, right = st.columns([1, 1.1], gap="medium")
                with left:
                    st.markdown("**Confusion matrix**")
                    st.altair_chart(confusion_chart(metrics["matrix"]), use_container_width=True)
                with right:
                    st.markdown("**Per-stage scores**")
                    st.table(metrics["per_stage"])


def representative_clip_start(rows, size):
    """Rank fully annotated clips by expert stage variety, transitions, and time."""
    best_rank = None
    best_start = 0
    for start in range(len(rows) - size + 1):
        stages = [row["expert"] for row in rows[start:start + size]]
        annotated = [stage for stage in stages if stage is not None]
        transitions = sum(a is not None and b is not None and a != b for a, b in zip(stages, stages[1:]))
        # When no fully annotated clip exists, prefer the best available
        # annotation coverage. Iteration in time order preserves the earliest tie.
        rank = (len(annotated), len(set(annotated)), transitions)
        if best_rank is None or rank > best_rank:
            best_rank, best_start = rank, start
    return best_start


def render_example_inspector(result):
    rows = result["rows"]
    size = result["clip_size"]
    with st.container(key="example-result"):
        st.subheader("Inspect the recording")
        st.caption(
            "The model can confuse some sleep stages. Select a window to compare its prediction with the expert label."
        )
        if result.get("excerpt"):
            st.caption("This bundled excerpt contains the saved 10-minute clip. Times refer to the original recording.")
        first = int(st.number_input(
            "First window in selected clip", min_value=1, max_value=len(rows) - size + 1,
            value=result["default_clip_start"] + 1, step=1, key=f"example_clip_{result['source'][1]}",
            disabled=len(rows) == size,
        )) - 1
        end = first + size
        clip = {
            **result,
            "source": (*result["source"], first),
            "rows": rows[first:end],
            "eeg": result["eeg"][first:end],
        }
        label = "Saved demo clip" if result.get("saved_demo") and first == result["default_clip_start"] else "Selected segment"
        st.caption(f"{label} · Windows {first + 1:,}–{end:,} of {len(rows):,}. Use Inspect a window to see its EEG.")
        show_result(clip, clip=True)


def render_png(result):
    gray, settings, stage, filename = result
    with st.container(key="vit-result"):
        st.subheader("Spectrogram analysis")
        st.caption(f"{filename} · {VIT_LABEL}")
        with st.container(key="vit-layout"):
            chart, details = st.columns([3.5, 1.35], gap="medium")
            chart.pyplot(spectrogram_figure(gray, settings), use_container_width=True)
            with details, st.container(key="vit-stage"):
                stage_badge("Predicted stage", stage)


def dashboard():
    st.set_page_config(page_title="EEG Sleep Stage Detection", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    page = st.session_state.get("workspace", "Overview")
    navigation_bar(page)
    if page == "Overview":
        overview()
    elif page == "Try an example":
        st.title("Example recording")
        st.caption("Sleep-EDF demonstration · held-out participant")
        show_cnn_validation()
        with st.container(key="example-controls"):
            example = example_controls()
        if example is not None:
            if example["note"]:
                st.info(example["note"])
            render_example_inspector(example)
            render_example_performance(example["rows"], excerpt=example.get("excerpt", False))
    else:
        st.title("Upload analysis")
        upload_reminder = st.empty()
        with st.container(key="upload-cards"):
            left, right = st.columns(2, gap="medium")
            with left:
                recording = edf_card()
            with right:
                spectrogram = png_card()
        if recording is not None:
            render_cnn(recording, "edf-result")
        if spectrogram is not None:
            render_png(spectrogram)
        if recording is None and spectrogram is None:
            upload_reminder.info("Add an EDF recording or a spectrogram PNG below, then run its model.")


if __name__ == "__main__":
    dashboard()
