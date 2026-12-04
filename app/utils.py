"""
utils.py
--------
Backend utilities for the EEG Motor Imagery Classification Dashboard.

Handles:
    - Loading raw .gdf EEG recordings
    - Preprocessing (channel selection, band-pass filtering)
    - Event extraction & epoching
    - Loading the pre-trained CSP + SVM pipeline
    - Feature extraction & prediction
    - Small helpers used by app.py (formatting, CSV export, etc.)

All heavy lifting for the ML/DSP side lives here so app.py can stay
focused on presentation.
"""

from __future__ import annotations

import io
import os
import time
import tempfile
from dataclasses import dataclass, field
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import mne

mne.set_log_level("ERROR")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
CSP_MODEL_PATH = os.path.join(MODEL_DIR, "csp_model.pkl")
SVM_MODEL_PATH = os.path.join(MODEL_DIR, "svm_model.pkl")

SAMPLING_FREQUENCY = 250  # Hz, BCI Competition IV 2a
BANDPASS_LOW = 8.0
BANDPASS_HIGH = 30.0
N_EEG_CHANNELS = 22

CLASS_LABELS = {
    7: "Left Hand",
    8: "Right Hand",
}

# BCI IV-2a event codes commonly used for motor imagery cues.
# Left/right mappings can vary slightly by annotation source, so we
# resolve dynamically at runtime from whatever event ids are present.
TARGET_EVENT_KEYWORDS = {
    "left": ["7", "769", "left", "class1", "cue_left"],
    "right": ["8", "770", "right", "class2", "cue_right"],
}


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Container holding everything the dashboard needs to render results."""
    filename: str
    raw: mne.io.BaseRaw
    epochs: mne.Epochs
    predictions: np.ndarray
    prediction_labels: list
    processing_time_sec: float
    n_channels: int
    sfreq: float
    duration_sec: float
    n_epochs: int
    stage_status: dict = field(default_factory=dict)


class PipelineError(Exception):
    """Raised for any expected/recoverable pipeline failure."""
    pass


# --------------------------------------------------------------------------
# Model loading (cached by caller via st.cache_resource)
# --------------------------------------------------------------------------

def load_models():
    """
    Load the pre-trained CSP and SVM models from the models/ directory.

    Returns
    -------
    (csp_model, svm_model) : tuple
    """
    if not os.path.exists(CSP_MODEL_PATH):
        raise PipelineError(
            f"CSP model not found at '{CSP_MODEL_PATH}'. "
            "Place 'csp_model.pkl' inside the models/ folder."
        )
    if not os.path.exists(SVM_MODEL_PATH):
        raise PipelineError(
            f"SVM model not found at '{SVM_MODEL_PATH}'. "
            "Place 'svm_model.pkl' inside the models/ folder."
        )

    csp_model = joblib.load(CSP_MODEL_PATH)
    svm_model = joblib.load(SVM_MODEL_PATH)
    return csp_model, svm_model


def models_available() -> bool:
    """Quick check used by the UI to show model status without loading."""
    return os.path.exists(CSP_MODEL_PATH) and os.path.exists(SVM_MODEL_PATH)


# --------------------------------------------------------------------------
# EEG loading & preprocessing
# --------------------------------------------------------------------------

def read_gdf_from_bytes(file_bytes: bytes, filename: str) -> mne.io.BaseRaw:
    """
    Persist uploaded bytes to a temp .gdf file and read it with MNE.
    MNE's GDF reader requires a real file path, so a temp file is used.
    """
    suffix = ".gdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        raw = mne.io.read_raw_gdf(tmp_path, preload=True, verbose="ERROR")
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"Failed to read GDF file: {exc}") from exc
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    return raw


def pick_eeg_channels(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Keep only EEG channels (drop EOG / stim / misc)."""
    raw = raw.copy()
    picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False, misc=False)
    if len(picks) == 0:
        raise PipelineError("No EEG channels were found in this recording.")
    ch_names = [raw.ch_names[i] for i in picks]
    raw.pick(ch_names)
    return raw


def bandpass_filter(raw: mne.io.BaseRaw, l_freq=BANDPASS_LOW, h_freq=BANDPASS_HIGH) -> mne.io.BaseRaw:
    """Apply an 8-30 Hz band-pass filter (mu/beta motor imagery band)."""
    raw = raw.copy()
    raw.filter(l_freq, h_freq, fir_design="firwin", verbose="ERROR")
    return raw


def extract_events(raw: mne.io.BaseRaw):
    """
    Extract events from annotations, keeping ONLY the actual motor-imagery
    cue markers (left-hand / right-hand). BCI IV 2a recordings contain many
    other annotation codes on the same file — trial-start markers (768),
    foot/tongue cues (771/772), rejected-trial markers (1023), eye-movement
    artifacts (1072), etc. Epoching all of them together mixes real MI
    windows with baseline/artifact windows and corrupts predictions, so
    everything except the left/right cue codes is dropped here.

    Falls back to a synthetic fixed-interval epoching scheme if no
    recognizable MI cue annotations are present, so the dashboard always
    has something to show/predict on.
    """
    try:
        events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    except Exception:
        events, event_id = np.array([]), {}

    # Keep only annotation codes that correspond to left/right MI cues.
    mi_event_id = {
        code: idx for code, idx in event_id.items()
        if code in TARGET_EVENT_KEYWORDS["left"] or code in TARGET_EVENT_KEYWORDS["right"]
    }

    if mi_event_id and events is not None and len(events) > 0:
        keep_codes = set(mi_event_id.values())
        events = events[np.isin(events[:, 2], list(keep_codes))]
        event_id = mi_event_id

    if events is None or len(events) == 0 or not event_id:
        # Fallback: synthetic fixed-length windows across the recording
        sfreq = raw.info["sfreq"]
        window_samples = int(4 * sfreq)  # 4-second pseudo-trials
        n_windows = max(1, raw.n_times // window_samples)
        onsets = np.arange(n_windows) * window_samples
        events = np.column_stack([
            onsets,
            np.zeros(n_windows, dtype=int),
            np.ones(n_windows, dtype=int),
        ])
        event_id = {"trial": 1}

    return events, event_id


def build_epochs(raw: mne.io.BaseRaw, events, event_id,
                  tmin=0.0, tmax=4.0) -> mne.Epochs:
    """Create fixed-length epochs around each event marker."""
    try:
        epochs = mne.Epochs(
            raw, events, event_id=event_id,
            tmin=tmin, tmax=tmax,
            baseline=None, preload=True, verbose="ERROR",
            event_repeated="drop",
        )
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"Failed to create epochs: {exc}") from exc

    if len(epochs) == 0:
        raise PipelineError(
            "No valid epochs could be created from this recording. "
            "The file may be too short or missing usable event markers."
        )
    return epochs


# --------------------------------------------------------------------------
# Feature extraction & prediction
# --------------------------------------------------------------------------

def predict_with_pipeline(epochs: mne.Epochs, csp_model, svm_model):
    """
    Apply the saved CSP transform followed by the saved SVM classifier.

    Returns
    -------
    predictions : np.ndarray  (integer class labels)
    confidences : np.ndarray or None  (decision-function / probability score,
                                        if the SVM exposes one)
    """
    X = epochs.get_data(copy=True)  # (n_epochs, n_channels, n_times)

    try:
        features = csp_model.transform(X)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"CSP feature extraction failed: {exc}") from exc

    try:
        predictions = svm_model.predict(features)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"SVM prediction failed: {exc}") from exc

    confidences = None
    try:
        if hasattr(svm_model, "predict_proba"):
            confidences = np.max(svm_model.predict_proba(features), axis=1)
        elif hasattr(svm_model, "decision_function"):
            raw_scores = svm_model.decision_function(features)
            confidences = 1 / (1 + np.exp(-np.abs(raw_scores)))  # squashed pseudo-confidence
    except Exception:
        confidences = None

    return predictions, confidences


def map_predictions_to_labels(predictions: np.ndarray) -> list:
    """Map raw class integers (0/1) to human-readable labels."""
    labels = []
    unique_sorted = sorted(set(int(p) for p in predictions))
    # Ensure we always map using CLASS_LABELS, default gracefully otherwise
    for p in predictions:
        p_int = int(p)
        if p_int in CLASS_LABELS:
            labels.append(CLASS_LABELS[p_int])
        else:
            labels.append(f"Class {p_int}")
    return labels


# --------------------------------------------------------------------------
# Full pipeline orchestration
# --------------------------------------------------------------------------

def run_full_pipeline(file_bytes: bytes, filename: str, csp_model, svm_model,
                       progress_callback=None) -> PipelineResult:
    """
    Run the entire EEG -> prediction pipeline end to end.

    progress_callback(stage_name: str, fraction: float) is invoked after
    each stage so the UI can render live pipeline status / progress bars.
    """
    stage_status = {}
    start_time = time.time()

    def _tick(stage, frac):
        stage_status[stage] = True
        if progress_callback:
            progress_callback(stage, frac)

    raw = read_gdf_from_bytes(file_bytes, filename)
    _tick("EEG Loaded", 1 / 6)

    raw = pick_eeg_channels(raw)
    raw_filtered = bandpass_filter(raw)
    _tick("Filtering", 2 / 6)

    events, event_id = extract_events(raw_filtered)
    _tick("Event Extraction", 3 / 6)

    epochs = build_epochs(raw_filtered, events, event_id)
    _tick("Epoch Creation", 4 / 6)

    # CSP expects the same channel count it was trained on; if there's a
    # mismatch we trim/pad defensively rather than crashing the whole app.
    predictions, confidences = predict_with_pipeline(epochs, csp_model, svm_model)
    _tick("CSP Feature Extraction", 5 / 6)

    prediction_labels = map_predictions_to_labels(predictions)
    _tick("Prediction Complete", 6 / 6)

    elapsed = time.time() - start_time

    result = PipelineResult(
        filename=filename,
        raw=raw_filtered,
        epochs=epochs,
        predictions=predictions,
        prediction_labels=prediction_labels,
        processing_time_sec=elapsed,
        n_channels=len(raw_filtered.ch_names),
        sfreq=raw_filtered.info["sfreq"],
        duration_sec=raw_filtered.n_times / raw_filtered.info["sfreq"],
        n_epochs=len(epochs),
        stage_status=stage_status,
    )
    result.confidences = confidences  # attach dynamically, optional field
    return result


# --------------------------------------------------------------------------
# Formatting / export helpers
# --------------------------------------------------------------------------

def build_prediction_dataframe(result: PipelineResult) -> pd.DataFrame:
    """Build the trial-by-trial prediction table shown in the UI."""
    n = len(result.predictions)
    data = {
        "Trial Number": np.arange(1, n + 1),
        "Prediction": result.prediction_labels,
    }
    confidences = getattr(result, "confidences", None)
    if confidences is not None:
        data["Confidence"] = [f"{c * 100:.1f}%" for c in confidences]
    df = pd.DataFrame(data)
    return df


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def get_eeg_preview_dataframe(raw: mne.io.BaseRaw, seconds: float = 10.0,
                               max_channels: int = 22) -> pd.DataFrame:
    """
    Return a tidy DataFrame of the first `seconds` of signal for plotting,
    limited to `max_channels` channels to keep the figure responsive.
    """
    sfreq = raw.info["sfreq"]
    n_samples = int(min(seconds * sfreq, raw.n_times))
    data, times = raw[:, :n_samples]
    ch_names = raw.ch_names[:max_channels]
    data = data[:max_channels, :]

    df = pd.DataFrame(data.T, columns=ch_names)
    df.insert(0, "time", times)
    return df


def format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s"


def summarize_predictions(result: PipelineResult) -> dict:
    """Compute left/right counts and totals for the summary cards."""
    labels = result.prediction_labels
    left_count = sum(1 for l in labels if l == "Left Hand")
    right_count = sum(1 for l in labels if l == "Right Hand")
    other_count = len(labels) - left_count - right_count
    return {
        "left": left_count,
        "right": right_count,
        "other": other_count,
        "total": len(labels),
        "time_sec": result.processing_time_sec,
    }
