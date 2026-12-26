# src/features/tonic.py
"""
Find the tonic (Sa) of a recording from its melody and its drone.

The note held most often is often Sa, but on some recordings it is Pa or Ma.
So every often-used note is taken as a candidate, and a small logistic
regression (models/train_tonic.py) scores how much each one looks like Sa, from:

- the melody: how much time is spent on each of the 12 notes above the
  candidate, over all frames and over held notes only;
- the drone: how strong the steady background tones are at those 12 notes, in
  three pitch ranges. The tanpura sounds Sa and Pa (or Ma) all the time, even
  while the singer is elsewhere.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import resample_poly, stft

C0 = 16.3516
MAX_CANDIDATES = 8
MIN_VOICED_FRAMES = 20

GRID_HZ = 55 * 2 ** (np.arange(600) / 120)  # 10-cent steps, 55-1760 Hz
BANDS = ((0, 180), (180, 360), (360, 600))  # 55-155, 155-440 and 440-1760 Hz
_SMOOTH = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
_SMOOTH /= _SMOOTH.sum()


def drone_spectrum(audio: np.ndarray, sr: int) -> np.ndarray:
    """How far each pitch in GRID_HZ stands out from its neighbours in a clip.

    Returns 3 rows: the level it exceeds 80% of the time, 50% of the time
    (high for tones that never stop, like a drone), and its average.
    """
    step = max(1, round(sr / 4410))
    audio, sr = resample_poly(audio, 1, step), sr / step
    n = 4096
    if len(audio) < n:
        audio = np.pad(audio, (0, n - len(audio)))
    freqs, _, Z = stft(audio, sr, "hann", n, n - 1024, padded=False, boundary=None)
    level = 20 * np.log10(np.abs(Z) + 1e-7)
    level = np.stack([np.interp(GRID_HZ, freqs, frame) for frame in level.T])
    level = level - median_filter(level, size=(1, 41), mode="nearest")
    return np.stack([np.percentile(level, 20, axis=0), np.percentile(level, 50, axis=0),
                     level.clip(0).mean(axis=0)]).astype("float32")


def _held(cents: np.ndarray) -> np.ndarray:
    """Frames where pitch stays within 50 cents for about 0.1 s around them."""
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(cents, 5, constant_values=np.nan), 11)
    return np.ptp(windows, axis=1) < 50


def _drone_features(drone: np.ndarray, tonic_hz: float) -> np.ndarray:
    start = (1200 * np.log2(tonic_hz / GRID_HZ[0]) % 1200) / 10
    features = []
    for row in drone:
        for low, high in BANDS:
            for note in range(12):
                centres = np.arange(round(start + 10 * note) % 120, len(row), 120)
                centres = centres[(centres >= low) & (centres < high)]
                near = (centres[:, None] + np.arange(-3, 4)).ravel()
                near = near[(near >= 0) & (near < len(row))]
                features.append(row[near].max() if len(near) else 0.0)
    return np.array(features)


def tonic_candidates(pitch_clips: list, drones: list):
    """pitch_clips is a list of (f0, voiced_flag, times), drones the matching
    drone_spectrum() results.

    Returns (candidate tonics in Hz, one row of features each), or (None, None)
    if there is too little pitch to go on.
    """
    cents, held = [], []
    for f0, voiced_flag, _times in pitch_clips:
        voiced = voiced_flag & ~np.isnan(f0)
        c = np.full(len(f0), np.nan)
        c[voiced] = 1200 * np.log2(f0[voiced] / C0)
        cents.append(c[voiced])
        held.append(_held(c)[voiced])
    cents, held = np.concatenate(cents), np.concatenate(held)
    if len(cents) < MIN_VOICED_FRAMES:
        return None, None

    hist = np.histogram(cents % 1200, 120, (0, 1200))[0] / len(cents)
    hist = np.convolve(np.r_[hist[-4:], hist, hist[:4]], _SMOOTH, "valid")
    peaks = np.where((hist >= np.roll(hist, 1)) & (hist > np.roll(hist, -1)))[0]
    peaks = peaks[np.argsort(-hist[peaks], kind="stable")][:MAX_CANDIDATES]

    drone, median = np.mean(drones, axis=0), np.median(cents)
    tonics, features = [], []
    for peak in peaks:
        centre = peak * 10 + 5
        from_centre = (cents - centre + 600) % 1200 - 600
        tonic = centre + np.median(from_centre[np.abs(from_centre) < 15])
        tonic += 1200 * np.floor((median - tonic) / 1200)  # the Sa below the middle of the melody
        tonic_hz = C0 * 2 ** (tonic / 1200)
        note = np.round((cents - tonic) / 100).astype(int) % 12
        tonics.append(tonic_hz)
        features.append(np.concatenate([
            np.bincount(note, minlength=12) / len(cents),
            np.bincount(note[held], minlength=12) / max(held.sum(), 1),
            _drone_features(drone, tonic_hz),
        ]))
    return np.array(tonics), np.array(features)


def find_tonic(model, pitch_clips: list, drones: list) -> float | None:
    """The best-scoring candidate in Hz, or None if there is too little pitch."""
    tonics, features = tonic_candidates(pitch_clips, drones)
    if tonics is None:
        return None
    return float(tonics[np.argmax(model.decision_function(features))])
