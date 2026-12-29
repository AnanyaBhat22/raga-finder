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
  bhairavi          0.73
  kambhoji          0.05
  mohanam           0.05
  none of these     0.10
Tonic: 146.8 Hz (estimated), from 40 clip(s)
Only knows: bhairavi, kalyani, kambhoji, mohanam, shankarabharanam, todi
```

- The scores rank the ragas. They are not the chance of being right.
- Use at least a minute and a half of audio, and more if you can. Below that, the tonic (Sa) can't be estimated reliably, so the answer is always "Not sure" unless you give the tonic.
- If you know the tonic, pass it in Hz: `--tonic 146.8`. This helps most when there is no tanpura or shruti box in the recording, because Pa can then be mistaken for Sa.
- WAV, MP3 and FLAC files work. For other formats, use the web page below.

### In your browser

```
uv run python main.py web
```

This opens a page where you can upload or record a song and see the raga, the scores and the Sa. It runs only on your computer, and your audio isn't sent anywhere. The browser converts formats such as M4A, AAC and WebM. Press Ctrl+C in the terminal to stop it.

## How it works

1. Take up to 40 clips of 20 seconds, spread evenly over the recording.
2. Track the pitch of the melody in each clip with pYIN.
3. Find the tonic. Each often-used note is a candidate, and a small logistic regression picks the one that best fits both the melody and the drone (the steady background tones of the tanpura).
4. Count which note is sounding now against which is sounding 0.3 seconds later, as a 12x12 table relative to the tonic.
5. Classify each clip with a Random Forest and average the scores.
6. Name the best raga only if it clearly beats "none of these". If another note could also be the tonic and clearly gives a different raga, show both instead.

## Results

Tested on 26 recordings (2,310 clips, 14 artists) from the Saraga Carnatic dataset. Each artist is predicted by a model trained only on the others.

| Features | Classes balanced | Clip accuracy | Macro F1 |
|---|---|---|---|
| Fine pitch histogram | no | 55% | 0.39 |
| Fine pitch histogram | yes | 59% | 0.46 |
| One bin per note | yes | 65% | 0.53 |
| **Note transitions (used)** | **yes** | **67%** | **0.55** |

These use Saraga's annotated tonics and only choose between the six ragas.

### Whole recordings, as `predict` does it

`predict` estimates the tonic itself and can also answer "none of these", having been trained on 150 Saraga recordings in 89 other ragas. A raga is named confidently only if it scores at least 0.10 above "none of these". Tested on singers, and unknown ragas, that were kept out of training:

| Recordings | Confident and right | Confident and wrong | Not sure |
|---|---|---|---|
| Six known ragas (30) | 16 | 0 | 14 |
| Other ragas (150) | - | 13 | 137 |

Before the "none of these" class was added, about half of the 150 were confidently misnamed. The 30 known recordings are 26 from Saraga plus 4 of the author's own.

F1 per raga, by clip: todi 0.80, bhairavi 0.74, kambhoji 0.64, kalyani 0.62, mohanam 0.47, shankarabharanam 0.00 (Saraga recordings only).

### Finding the tonic

A wrong tonic usually means a wrong raga, so this was tested by itself on Saraga's 176 recordings, again leaving each singer out:

| 20 s clips used | Most held note | Melody and drone (used) |
|---|---|---|
| 1 | 65% | 84% |
| 6 | 86% | 99% |
| 40 | 90% | 99% |

Sixteen of Saraga's tonic annotations appear to be wrong, giving Pa or Ma instead of Sa. They were found with this method, and are corrected in `src/data_prep/annotated_tonic.py`, which gives the evidence. The scores above count the corrected values as the truth.

### Limitations

- **It is cautious.** Nearly half of the recordings in ragas it knows get "Not sure".
- **Some unknown ragas are still misnamed,** mostly close relatives, such as Kamas or Harikambhoji as kambhoji, and Sindhubhairavi as todi.
- **Shankarabharanam is not recognised yet.** There are only 4 recordings of it to learn from.
- **The test is small.** The features and margin were chosen using the same recordings, so expect somewhat lower accuracy on new music.
- Note transitions beat simple note counts by only about 2 points, so the model relies mostly on which notes are used, not on phrases.

## Rebuilding the model

This needs the Saraga Carnatic dataset, which is a large download and has its own licence terms. Run these from the project folder, in order:

```
uv run python src/data_prep/download_saraga.py
uv run python src/data_prep/build_metadata.py
uv run python src/data_prep/segment_audio.py
uv run python src/data_prep/extract_pitch.py --batch
uv run python src/data_prep/extract_other_ragas.py
uv run python src/models/train_tonic.py
uv run python src/features/pitch_histogram.py
uv run python src/models/save_model.py
```

The two pitch extraction steps are slow; the second took about 30 minutes on a 12-thread computer. Everything it produces goes in `data/`, which is not in git.

### Adding your own recordings

Put audio files (WAV, MP3 or FLAC, at least 3 minutes each if you can, without long drum solos) in `data/raw/my_recordings/`, with a `recordings.csv` listing them:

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

### Teaching it Kamas

Saraga has only four singers in Kamas, too few to learn it well, so the included model doesn't know it. To add it, list recordings with the raga `kamas` in `recordings.csv`, by at least six other singers, and rebuild as above. Saraga's own Kamas recordings are then used too. Kamas and kambhoji share most of their notes, so check the scores afterwards. More ragas can be allowed in `EXTRA_RAGAS` in `src/data_prep/build_metadata.py`.

`src/data_prep/download_youtube.py --raga kamas` can help you find recordings. Use only what you are allowed to.

To score the model:

```
uv run python src/models/train_baseline.py            # per-raga results
uv run python src/models/train_baseline.py --compare  # features and balancing
uv run python src/models/evaluate_predict.py          # the predict command's method
uv run python src/models/train_tonic.py               # finding the tonic (also saves it)
```

## Tests

```
uv run python -m unittest discover -s tests
```

They take under a minute and use generated audio, so they don't need the dataset.

## Layout

| Path | Contents |
|---|---|
| `main.py` | The `predict` and `web` commands |
| `src/data_prep/` | Download, clip, track pitch, read tonics |
| `src/features/` | Pitch features, finding the tonic, and the artist split |
| `src/models/` | Training, evaluation and prediction |
| `src/web/` | The web page and its local server |
| `models/` | The saved raga model and tonic finder |
| `tests/` | Tests |
