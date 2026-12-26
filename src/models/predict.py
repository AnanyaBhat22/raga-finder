# src/models/predict.py
"""
Predict the raga of a new recording with the model from save_model.py.

Up to MAX_CLIPS 20-second clips are spread evenly over the recording. Together
they give one tonic (features/tonic.py), each clip is classified, and the clip
scores are averaged. Besides the known ragas the model has an OTHER class,
trained on recordings in ragas it doesn't know, so it can turn those away.

Using many clips matters: one 20 s clip gives the right tonic only about 85% of
the time, and a wrong tonic usually means a wrong raga.
"""
import os
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf

from data_prep.extract_pitch import estimate_tonic, extract_f0, prepare_pitch_tracking
from data_prep.segment_audio import CLIP_SECONDS, HOP_SECONDS
from features.note_transitions import pitch_to_transitions
from features.tonic import drone_spectrum, find_tonic

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "raga_model.joblib"
TONIC_MODEL_PATH = MODEL_PATH.with_name("tonic_model.joblib")
MAX_CLIPS = 40

OTHER = "other"

# The best raga must score this much more than OTHER to be a confident answer.
# Chosen with evaluate_predict.py, which prints the trade-off: a higher margin
# misnames fewer unknown ragas but is unsure about more known ones.
MIN_MARGIN = 0.10

# Used instead for a model saved without the OTHER class.
MIN_SCORE = 0.35

# With fewer clips than this (about a minute and a half) an estimated tonic is
# wrong too often to be confident whatever the score. Doesn't apply to a given
# tonic. train_tonic.py and evaluate_predict.py print results by clip count.
MIN_CLIPS_FOR_TONIC = 6


def pick_evenly(n_available: int, n_wanted: int) -> np.ndarray:
    """Indices of up to n_wanted items spread evenly over n_available."""
    if n_available <= n_wanted:
        return np.arange(n_available)
    return ((np.arange(n_wanted) + 0.5) * n_available / n_wanted).astype(int)


def clip_starts(duration: float) -> np.ndarray:
    """Start times (sec) of the clips to analyse in a recording."""
    starts = np.arange(0, max(duration - CLIP_SECONDS, 0) + 1e-6, HOP_SECONDS)
    return starts[pick_evenly(len(starts), MAX_CLIPS)]


def judge(classes, scores):
    """Returns (ranked known ragas with scores, OTHER's score or None, whether
    the best raga clears the margin)."""
    by_class = dict(zip([str(c) for c in classes], [float(s) for s in scores]))
    other = by_class.pop(OTHER, None)
    ranked = sorted(by_class.items(), key=lambda rs: -rs[1])
    best = ranked[0][1]
    return ranked, other, best >= MIN_SCORE if other is None else best - other >= MIN_MARGIN


def classify_pitch(clf, pitch_clips: list, tonic_hz: float | None = None):
    """pitch_clips is a list of (f0, voiced_flag, times).

    Returns (scores, tonic_hz): scores is one averaged value per class in
    clf.classes_, or None if no pitch was found. Without a tonic, the most
    held note is used, which is less reliable than find_tonic().
    """
    voiced = [(f0, flag & ~np.isnan(f0), times) for f0, flag, times in pitch_clips]
    voiced = [clip for clip in voiced if clip[1].any()]
    if not voiced:
        return None, tonic_hz
    if tonic_hz is None:
        pooled = np.concatenate([f0[flag] for f0, flag, _ in voiced])
        tonic_hz, _ = estimate_tonic(pooled, np.ones(len(pooled), dtype=bool))

    X = np.vstack([pitch_to_transitions(*clip, tonic_hz) for clip in voiced])
    X = X[X.sum(axis=1) > 0]
    if len(X) == 0:
        return None, tonic_hz
    return clf.predict_proba(X).mean(axis=0), tonic_hz


def _analyse_clip(audio_path: str, offset: float):
    f0, voiced_flag, times, audio, sr = extract_f0(audio_path, offset=offset, duration=CLIP_SECONDS)
    return (f0, voiced_flag, times), drone_spectrum(audio, sr)


def predict_file(audio_path: Path, tonic_hz: float | None = None, model_path: Path = MODEL_PATH) -> dict:
    """Returns ranked (raga, score) pairs, the OTHER score, whether the top
    raga is confident, the tonic used, and how many clips were analysed."""
    clf = joblib.load(model_path)
    tonic_given = tonic_hz is not None
    starts = clip_starts(sf.info(str(audio_path)).duration)

    prepare_pitch_tracking()
    n_jobs = min(len(starts), max(1, (os.cpu_count() or 2) // 2))
    pitch_clips, drones = zip(*joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_analyse_clip)(str(audio_path), float(s)) for s in starts
    ))
    if not tonic_given:
        tonic_hz = find_tonic(joblib.load(TONIC_MODEL_PATH), pitch_clips, drones)
    scores, tonic_hz = classify_pitch(clf, pitch_clips, tonic_hz)
    ranked, other, clear = ([], None, False) if scores is None else judge(clf.classes_, scores)
    too_short = not tonic_given and len(starts) < MIN_CLIPS_FOR_TONIC
    return {
        "ranked": ranked,
        "other_score": other,
        "confident": clear and not too_short,
        "too_short": too_short,
        "tonic_hz": tonic_hz,
        "n_clips": len(starts),
    }
