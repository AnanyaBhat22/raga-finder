# Raga finder

Identifies the raga of a Carnatic music recording from its audio.

It knows six ragas: **bhairavi, kalyani, kambhoji, mohanam, shankarabharanam and todi**. When the evidence is weak it says "Not sure" and gives the closest match.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 or newer. The trained model is included, so you don't need the dataset to make predictions.

```
git clone https://github.com/AnanyaBhat22/raga-finder.git
cd raga-finder
uv sync
uv run python main.py predict "path/to/recording.mp3"
```

Example output:

```
Raga: bhairavi
  bhairavi          0.66
  todi              0.09
  kambhoji          0.08
Tonic: 295.4 Hz (estimated), from 40 clip(s)
Only knows: bhairavi, kalyani, kambhoji, mohanam, shankarabharanam, todi
```

- The scores rank the ragas. They are not the chance of being right.
- Use at least 3 minutes of audio. Below that, the tonic (Sa) can't be estimated reliably, so the answer is always "Not sure" unless you give the tonic.
- If you know the tonic, pass it in Hz: `--tonic 146.8`.
- WAV, MP3 and FLAC files work.

## How it works

1. Take up to 40 clips of 20 seconds, spread evenly over the recording.
2. Track the pitch of the melody in each clip with pYIN.
3. Estimate the tonic as the pitch class held most often across all the clips.
4. Count which note is sounding now against which is sounding 0.3 seconds later, as a 12x12 table relative to the tonic.
5. Classify each clip with a Random Forest and average the scores.

## Results

Tested on 26 recordings (2,310 clips, 14 artists) from the Saraga Carnatic dataset. Each artist is predicted by a model trained only on the others.

| Features | Classes balanced | Clip accuracy | Macro F1 |
|---|---|---|---|
| Fine pitch histogram | no | 55% | 0.39 |
| Fine pitch histogram | yes | 59% | 0.46 |
| One bin per note | yes | 65% | 0.53 |
| **Note transitions (used)** | **yes** | **67%** | **0.55** |

These use the dataset's annotated tonics. For whole recordings with the tonic estimated, as in `predict`, **21 of 26 are right**. 17 of the 26 score high enough for a confident answer, and 15 of those 17 are right.

The saved model is also trained on 4 of the author's own recordings (39 clips, one singer). They left accuracy on the Saraga recordings about the same.

F1 per raga, by clip: todi 0.80, bhairavi 0.74, kambhoji 0.64, kalyani 0.62, mohanam 0.47, shankarabharanam 0.00.

### Limitations

- **Shankarabharanam is never recognised.** The training data has only 4 recordings of it, from 3 singers.
- **Other ragas can be misnamed.** In a check of 11 recordings in ragas it doesn't know, it confidently gave a wrong name to 3.
- **The test is small.** The features and confidence limits were chosen using the same 26 recordings, so expect somewhat lower accuracy on new music.
- Note transitions beat simple note counts by only about 2 points, so the model relies mostly on which notes are used, not on phrases.

## Rebuilding the model

This needs the Saraga Carnatic dataset, which is a large download and has its own licence terms. Run these from the project folder, in order:

```
uv run python src/data_prep/download_saraga.py
uv run python src/data_prep/build_metadata.py
uv run python src/data_prep/segment_audio.py
uv run python src/data_prep/extract_pitch.py --batch
uv run python src/features/pitch_histogram.py
uv run python src/models/save_model.py
```

Pitch extraction is the slow step. Everything it produces goes in `data/`, which is not in git.

### Adding your own recordings

Put audio files (WAV, MP3 or FLAC, at least 3 minutes each if you can) in `data/raw/my_recordings/`, with a `recordings.csv` listing them:

```
file,raga,artist,tonic_hz
song1.wav,mohanam,Singer 1,196.0
```

Use the same artist name for everything one person sings. `tonic_hz` is their Sa in Hz. Then import them and rebuild:

```
uv run python src/data_prep/import_recordings.py
uv run python src/features/pitch_histogram.py
uv run python src/models/save_model.py
```

To score the model:

```
uv run python src/models/train_baseline.py            # per-raga results
uv run python src/models/train_baseline.py --compare  # features and balancing
uv run python src/models/evaluate_predict.py          # the predict command's method
```

## Tests

```
uv run python -m unittest discover -s tests
```

They take a few seconds and use generated audio, so they don't need the dataset.

## Layout

| Path | Contents |
|---|---|
| `main.py` | The `predict` command |
| `src/data_prep/` | Download, clip, track pitch, read tonics |
| `src/features/` | Pitch features and the artist split |
| `src/models/` | Training, evaluation and prediction |
| `models/` | The saved model |
| `tests/` | Tests |
