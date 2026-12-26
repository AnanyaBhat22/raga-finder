# src/data_prep/extract_pitch.py
"""
Pitch (f0) extraction and tonic estimation for raga classification.

Tonic heuristic: the tonic (Sa) is treated as the most frequently held pitch
class across a clip, since it's continuously reinforced by the tanpura drone
and is the resting/cadential tone a soloist keeps returning to. Voiced f0
estimates are folded into pitch-class bins (mod one octave); the modal bin
is taken as the tonic pitch class, and the tonic frequency is reconstructed
from the actual samples in that bin (so the correct octave falls out of the
data rather than being assumed).

This is a simplification of established tonic-identification methods (e.g.
Gulati et al.) and is not state-of-the-art - it can make octave errors, and
on a clip where the soloist lingers on Pa or Ma more than Sa it can pick the
wrong scale degree entirely. That's exactly why this module validates on a
handful of real clips (with plots you can inspect against your own ear)
before anyone batch-runs ict over the full clip set.
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

FMIN = librosa.note_to_hz("C2")  # ~65 Hz - low male voice
FMAX = librosa.note_to_hz("C6")  # ~1047 Hz - high female voice / violin


def extract_f0(audio_path: str, sr_target: int = 44100, offset: float = 0.0, duration: float | None = None):
    """Load a clip and run pYIN pitch tracking. offset/duration (sec) read just
    part of a longer file.

    Returns f0 (Hz, NaN where unvoiced), voiced_flag (bool array), frame
    times (sec), the loaded audio, and its sample rate.
    """
    audio, sr = librosa.load(audio_path, sr=sr_target, mono=True, offset=offset, duration=duration)
    f0, voiced_flag, _voiced_prob = librosa.pyin(audio, fmin=FMIN, fmax=FMAX, sr=sr)
    times = librosa.times_like(f0, sr=sr)
    return f0, voiced_flag, times, audio, sr


def prepare_pitch_tracking():
    """Call this before running extract_f0() in several processes at once.

    librosa compiles parts of pYIN the first time it runs and saves the result.
    If several processes do that together, the saved copy can be corrupt, and
    then every later run crashes. Tracking a short tone here first avoids it.
    """
    sr = 44100
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr)
    librosa.pyin(tone.astype(np.float32), fmin=FMIN, fmax=FMAX, sr=sr)


def estimate_tonic(f0: np.ndarray, voiced_flag: np.ndarray, cents_resolution: int = 10):
    """Estimate tonic (Hz) as the modal pitch class of voiced f0 frames.

    Returns (tonic_hz, confidence) where confidence is the fraction of
    voiced frames that fall in the winning pitch-class bin. Returns
    (None, None) if there are no voiced frames at all.
    """
    voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]
    if len(voiced_f0) == 0:
        return None, None

    cents = 1200 * np.log2(voiced_f0 / librosa.note_to_hz("C0"))
    pitch_class_cents = cents % 1200

    n_bins = 1200 // cents_resolution
    hist, bin_edges = np.histogram(pitch_class_cents, bins=n_bins, range=(0, 1200))
    peak_bin = int(np.argmax(hist))
    bin_lo, bin_hi = bin_edges[peak_bin], bin_edges[peak_bin + 1]

    in_peak_bin = (pitch_class_cents >= bin_lo) & (pitch_class_cents < bin_hi)
    tonic_hz = float(np.median(voiced_f0[in_peak_bin]))
    confidence = float(hist[peak_bin] / len(voiced_f0))
    return tonic_hz, confidence


def validate_sample(audio_path: str, out_dir: Path, label: str = "") -> dict:
    """Run extraction on one clip, print sanity-check stats, and save a
    pitch-contour plot (with the estimated tonic and its octaves marked) so
    it can be checked against the clip by ear.
    """
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    f0, voiced_flag, times, audio, sr = extract_f0(audio_path)
    tonic_hz, tonic_conf = estimate_tonic(f0, voiced_flag)

    pct_voiced = float(np.mean(voiced_flag)) if len(voiced_flag) else 0.0
    f0_voiced = f0[voiced_flag & ~np.isnan(f0)]

    print(f"--- {label or audio_path} ---")
    print(f"  duration: {len(audio) / sr:.1f}s, voiced: {pct_voiced:.0%} of frames")
    if len(f0_voiced):
        print(
            f"  f0 range: {np.min(f0_voiced):.1f}-{np.max(f0_voiced):.1f} Hz, "
            f"median {np.median(f0_voiced):.1f} Hz"
        )
    if tonic_hz:
        print(f"  estimated tonic: {tonic_hz:.1f} Hz (confidence {tonic_conf:.0%})")
    else:
        print("  estimated tonic: could not estimate (no voiced frames)")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, f0, linewidth=0.8)
    if tonic_hz:
        ax.axhline(tonic_hz, color="red", linestyle="--", label=f"tonic ({tonic_hz:.0f} Hz)")
        for mult in (2.0, 0.5):
            ax.axhline(tonic_hz * mult, color="red", linestyle=":", alpha=0.4)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("f0 (Hz)")
    ax.set_title(label or Path(audio_path).name)
    ax.legend(loc="upper right")
    fig.tight_layout()

    fig_path = out_dir / f"{Path(audio_path).stem}_pitch.png"
    fig.savefig(fig_path, dpi=100)
    plt.close(fig)
    print(f"  saved pitch plot: {fig_path}")

    return {"tonic_hz": tonic_hz, "tonic_confidence": tonic_conf, "pct_voiced": pct_voiced}


def run_validation(clip_manifest_csv: Path, out_dir: Path, n_per_raga: int = 1, seed: int = 42) -> pd.DataFrame:
    """Sample a handful of clips per raga, extract pitch, and save plots.

    Nothing here writes to the batch output path - this is purely a
    sanity-check step to run and eyeball/listen to before extract_all().
    """
    df = pd.read_csv(clip_manifest_csv)
    sample = df.groupby("raga", group_keys=False).sample(n=n_per_raga, random_state=seed)

    results = []
    for _, row in sample.iterrows():
        label = f"{row['raga']} / {row['artist']} / {Path(row['clip_path']).name}"
        res = validate_sample(row["clip_path"], out_dir, label=label)
        res.update({"raga": row["raga"], "artist": row["artist"], "clip_path": row["clip_path"]})
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n=== Validation summary ===")
    print(results_df[["raga", "artist", "tonic_hz", "tonic_confidence", "pct_voiced"]].to_string(index=False))
    return results_df


def extract_all(clip_manifest_csv: Path, out_dir: Path) -> pd.DataFrame:
    """Batch pitch extraction over every clip in the manifest. Only run this
    once run_validation()'s output looks sane - see module docstring.

    The tonic (tanpura drone pitch) is fixed for an entire concert, so it is
    estimated once per recording_id by pooling voiced f0 across all of that
    recording's clips, then applied to every clip from it - rather than
    estimated independently per 20s clip. A single short clip can land on a
    stretch of melody that never cadences back to Sa, which produces a
    noisy, low-confidence per-clip estimate for no good reason when the
    recording's other clips almost certainly contain plenty of cadences.
    """
    df = pd.read_csv(clip_manifest_csv)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_clip_pitch = {}
    voiced_f0_by_recording = {}
    for i, row in df.iterrows():
        f0, voiced_flag, times, _audio, _sr = extract_f0(row["clip_path"])

        npz_path = out_dir / f"{Path(row['clip_path']).stem}_pitch.npz"
        np.savez(npz_path, f0=f0, voiced_flag=voiced_flag, times=times)
        per_clip_pitch[i] = str(npz_path)

        rec_voiced = f0[voiced_flag & ~np.isnan(f0)]
        voiced_f0_by_recording.setdefault(row["recording_id"], []).append(rec_voiced)

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(df)} clips: pitch extracted")

    tonic_by_recording = {}
    for recording_id, chunks in voiced_f0_by_recording.items():
        pooled_f0 = np.concatenate(chunks)
        pooled_voiced_flag = np.ones_like(pooled_f0, dtype=bool)
        tonic_hz, tonic_conf = estimate_tonic(pooled_f0, pooled_voiced_flag)
        tonic_by_recording[recording_id] = (tonic_hz, tonic_conf)
    print(f"Estimated tonic for {len(tonic_by_recording)} recordings (pooled across their clips)")

    rows = []
    for i, row in df.iterrows():
        tonic_hz, tonic_conf = tonic_by_recording[row["recording_id"]]
        rows.append({
            "clip_path": row["clip_path"],
            "pitch_path": per_clip_pitch[i],
            "raga": row["raga"],
            "artist": row["artist"],
            "recording_id": row["recording_id"],
            "tonic_hz": tonic_hz,
            "tonic_confidence": tonic_conf,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir.parent / "pitch_manifest.csv", index=False)
    print(f"Extracted pitch for {len(out_df)} clips")
    return out_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", action="store_true",
        help="Run full extraction over all clips. Default is validation-only "
             "on a handful of sample clips - inspect those first.",
    )
    parser.add_argument("--n-per-raga", type=int, default=1, help="Clips to sample per raga in validation mode.")
    args = parser.parse_args()

    clip_manifest = Path("data/processed/clip_manifest.csv")
    if args.batch:
        extract_all(clip_manifest, out_dir=Path("data/processed/pitch"))
    else:
        run_validation(clip_manifest, out_dir=Path("data/processed/pitch_validation"), n_per_raga=args.n_per_raga)
