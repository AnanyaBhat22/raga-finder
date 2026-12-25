# src/features/note_transitions.py
"""
Note-transition feature, per clip: which note is sounding now vs 0.3 s later.

Pitch is rounded to the nearest of 12 semitones above the tonic, and every
pair of voiced frames LAG_SECONDS apart is counted in a 12x12 table (a coarse
version of the "time-delayed melody surface" used in raga recognition).
Held notes land on the diagonal, movement between notes lands off it.

Bins are centred on the semitones, unlike pitch_histogram.py's 20-cent bins,
so small intonation differences between singers don't move a note between bins.
"""
import numpy as np

N_NOTES = 12
LAG_SECONDS = 0.3


def clip_to_transitions(npz_path: str, tonic_hz: float) -> np.ndarray:
    data = np.load(npz_path)
    return pitch_to_transitions(data["f0"], data["voiced_flag"], data["times"], tonic_hz)


def pitch_to_transitions(f0, voiced_flag, times, tonic_hz: float) -> np.ndarray:
    """Returns the flattened 12x12 table (row = note now, col = note later),
    as proportions summing to 1, or all zeros if there are no voiced pairs."""
    f0 = np.where(voiced_flag, f0, np.nan)
    lag = max(1, round(LAG_SECONDS / (times[1] - times[0])))

    semitones = 12 * np.log2(f0 / tonic_hz)
    now, later = semitones[:-lag], semitones[lag:]
    voiced = ~np.isnan(now) & ~np.isnan(later)
    now = (np.round(now[voiced]) % N_NOTES).astype(int)
    later = (np.round(later[voiced]) % N_NOTES).astype(int)

    counts = np.bincount(now * N_NOTES + later, minlength=N_NOTES**2)
    return counts / max(counts.sum(), 1)


def to_semitone_histogram(transitions: np.ndarray) -> np.ndarray:
    """Drop the order information: how much time is spent on each note."""
    return transitions.reshape(-1, N_NOTES, N_NOTES).sum(axis=2)
