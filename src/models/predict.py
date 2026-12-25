# src/models/predict.py
"""
Predict the raga of a new recording with the model from save_model.py.

Up to MAX_CLIPS 20-second clips are spread evenly over the recording. Their
pitch is pooled to estimate one tonic, each clip is classified, and the clip
scores are averaged. Besides the known ragas the model has an OTHER class,
trained on recordings in ragas it doesn't know, so it can turn those away.

Pooling matters: one 20 s clip gives the right tonic
only about 60% of the time, and a wrong tonic usually means a wrong raga.
"""
import os
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf

from data_prep.extract_pitch import estimate_tonic, extract_f0
from data_prep.segment_audio import CLIP_SECONDS, HOP_SECONDS
from features.note_transitions import pitch_to_transitions

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "raga_model.joblib"
MAX_CLIPS = 40

OTHER = "other"

# The best raga must score this much more than OTHER to be a confident answer.
# Chosen with evaluate_predict.py, which prints the trade-off: a higher margin
# misnames fewer unknown ragas but is unsure about more known ones.
MIN_MARGIN = 0.10

# Used instead for a model saved without the OTHER class.
MIN_SCORE = 0.35

# With fewer clips than this (about 3 minutes) an estimated tonic is wrong too
# often to be confident whatever the score. Doesn't apply to a given tonic.
MIN_CLIPS_FOR_TONIC = 12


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
    clf.classes_, or None if no pitch was found.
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


def _clip_pitch(audio_path: str, offset: float):
    f0, voiced_flag, times, _audio, _sr = extract_f0(audio_path, offset=offset, duration=CLIP_SECONDS)
    return f0, voiced_flag, times


def predict_file(audio_path: Path, tonic_hz: float | None = None, model_path: Path = MODEL_PATH) -> dict:
    """Returns ranked (raga, score) pairs, the OTHER score, whether the top
    raga is confident, the tonic used, and how many clips were analysed."""
    clf = joblib.load(model_path)
    tonic_given = tonic_hz is not None
    starts = clip_starts(sf.info(str(audio_path)).duration)

    n_jobs = min(len(starts), max(1, (os.cpu_count() or 2) // 2))
    pitch_clips = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_clip_pitch)(str(audio_path), float(s)) for s in starts
    )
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
