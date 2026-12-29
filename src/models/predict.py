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
from features.tonic import drone_spectrum, rank_tonics, tonic_candidates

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

# A candidate tonic scoring within this much of the best one might be the real
# one. If it gives a different raga, and clearly, the answer is left open. This
# matters most for singing without a tanpura, where Pa is easily taken for Sa.
TONIC_LEAD = 2.0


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


def sa_name(tonic_hz: float) -> str:
    """The nearest Western note, as singers name their shruti."""
    notes = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return notes[round(12 * np.log2(tonic_hz / 261.6256)) % 12]


def verdict(result: dict) -> str:
    """The answer in words, from predict_file()'s result."""
    best, score = result["ranked"][0]
    if result["sa_choices"]:
        return "Not sure. It depends on which note is Sa"
    if result["confident"]:
        return f"Raga: {best}"
    if result["other_score"] is not None and result["other_score"] > score:
        return f"Not sure. It may be a raga I don't know. Closest match: {best}"
    return f"Not sure. Closest match: {best}"


def known_ragas(model_path: Path = MODEL_PATH) -> list[str]:
    return [str(c) for c in joblib.load(model_path).classes_ if c != OTHER]


def classify_pitch(clf, pitch_clips: list, tonic_hz: float | None = None):
    """pitch_clips is a list of (f0, voiced_flag, times).

    Returns (scores, tonic_hz): scores is one averaged value per class in
    clf.classes_, or None if no pitch was found. Without a tonic, the most
    held note is used, which is less reliable than rank_tonics().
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


def answer(clf, pitch_clips: list, tonics: list) -> dict:
    """The answer for (tonic in Hz, score) pairs, best first, as from
    rank_tonics(). "sa_choices" is empty, or holds the answer for each tonic
    that might be the real one, if they lead to different ragas."""

    def for_tonic(tonic_hz):
        scores, tonic_hz = classify_pitch(clf, pitch_clips, tonic_hz)
        ranked, other, clear = ([], None, False) if scores is None else judge(clf.classes_, scores)
        return {"ranked": ranked, "other_score": other, "confident": clear, "tonic_hz": tonic_hz}

    best = for_tonic(tonics[0][0] if tonics else None)
    choices = []
    if best["ranked"]:
        ragas = {best["ranked"][0][0]}
        for tonic_hz, score in tonics[1:]:
            if tonics[0][1] - score < TONIC_LEAD:
                choice = for_tonic(tonic_hz)
                if choice["confident"] and choice["ranked"][0][0] not in ragas:
                    ragas.add(choice["ranked"][0][0])
                    choices.append(choice)
    if not choices:
        return {**best, "sa_choices": []}
    return {**best, "confident": False, "sa_choices": [best, *choices]}


def _analyse_clip(audio_path: str, offset: float):
    f0, voiced_flag, times, audio, sr = extract_f0(audio_path, offset=offset, duration=CLIP_SECONDS)
    return (f0, voiced_flag, times), drone_spectrum(audio, sr)


def predict_file(audio_path: Path, tonic_hz: float | None = None, model_path: Path = MODEL_PATH) -> dict:
    """Returns ranked (raga, score) pairs, the OTHER score, whether the top
    raga is confident, the tonic used, other possible answers if the tonic is in
    doubt (see answer()), and how many clips were analysed."""
    clf = joblib.load(model_path)
    tonic_given = tonic_hz is not None
    starts = clip_starts(sf.info(str(audio_path)).duration)

    prepare_pitch_tracking()
    n_jobs = min(len(starts), max(1, (os.cpu_count() or 2) // 2))
    pitch_clips, drones = zip(*joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_analyse_clip)(str(audio_path), float(s)) for s in starts
    ))
    if tonic_given:
        tonics = [(tonic_hz, 0.0)]
    else:
        tonics = rank_tonics(joblib.load(TONIC_MODEL_PATH), *tonic_candidates(pitch_clips, drones))
    result = answer(clf, pitch_clips, tonics)
    too_short = not tonic_given and len(starts) < MIN_CLIPS_FOR_TONIC
    return {**result, "confident": result["confident"] and not too_short, "too_short": too_short, "n_clips": len(starts)}
