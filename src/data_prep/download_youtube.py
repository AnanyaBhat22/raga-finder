# /// script
# requires-python = ">=3.13"
# dependencies = ["yt-dlp[default]", "imageio-ffmpeg"]
# ///
"""
Save the audio of YouTube videos as WAV files.

    uv run src/data_prep/download_youtube.py

Paste the links when it asks, or put them after the command in quotes. To search
by raga instead, and choose from a list:

    uv run src/data_prep/download_youtube.py --raga kamas

The search goes by titles, which can be wrong, so listen before training. Only the
sound is downloaded, not the picture. Files go to data/raw/youtube/, which stays
off GitHub, and downloads.csv there lists the title, channel and link of each.

uv fetches yt-dlp and FFmpeg for this script only, on the first run. YouTube
changes often. If downloads stop working, get the newest yt-dlp with
`uv run --refresh src/data_prep/download_youtube.py`.

Download only what you are allowed to use.
"""
import argparse
import csv
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "youtube"
FIELDS = ["file", "title", "channel", "minutes", "link"]

MIN_MINUTES, MAX_MINUTES = 4, 75

# Other names for a raga that plain_words() doesn't already make the same.
OTHER_NAMES = {"kamas": ["khamach"], "kamboji": ["kambodhi"]}
# "Sindhu Bhairavi" is not bhairavi, "Hari Kambhoji" is not kambhoji, and so on.
OTHER_RAGA_STARTS = set("sindhu ananda nata hari yadukula yamuna hamir hameer purvi poorvi mohana".split())
UNWANTED = set("""hindustani raag khamaj thumri bhajan ragamalika ragamalikas lesson lessons class tutorial learn learning
    practice singalong karaoke shorts jukebox instrumental violin veena flute nadaswaram nadhaswaram saxophone mandolin
    keyboard piano guitar sitar sarod santoor bansuri chitravina clarinet dance bharatanatyam reaction""".split())


class Problem(Exception):
    """Something to tell the user about one link."""


def ask_for_links() -> list[str]:
    print("Paste YouTube links, one per line. Press Enter on an empty line to start.")
    lines = []
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        lines.append(line)
    return " ".join(lines).split()


def plain_words(text: str) -> list[str]:
    """Words with the usual spelling differences removed: Khamas and Kamaas both
    become kamas, Thodi todi, and Shankarabharanam sankarabarana."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    words = re.findall(r"[^\W\d_]+", text)
    return [re.sub(r"(.)\1+", r"\1", re.sub("(?<!^)h", "", w)).removesuffix("m") or w for w in words]


def raga_names(raga: str) -> list[str]:
    return [raga, *OTHER_NAMES.get("".join(plain_words(raga)), [])]


def title_fits(title: str, raga: str) -> bool:
    """Whether a title names this raga and nothing shows it to be unsuitable."""
    words = plain_words(title)
    if set(words) & {w for u in UNWANTED for w in plain_words(u)}:
        return False
    starts = {w for u in OTHER_RAGA_STARTS for w in plain_words(u)}
    for name in raga_names(raga):
        wanted = plain_words(name)
        for i in range(len(words) - len(wanted) + 1):
            if words[i:i + len(wanted)] == wanted and not (i and words[i - 1] in starts):
                return True
    return False


def search(raga: str, output_dir: Path) -> list[dict]:
    """Videos that look like vocal performances in a raga, best matches first."""
    import yt_dlp

    found = {}
    options = {"quiet": True, "no_warnings": True, "extract_flat": True}
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            for name in raga_names(raga):
                for query in (f"{name} raga carnatic vocal", f"{name} ragam krithi concert"):
                    for video in ydl.extract_info(f"ytsearch30:{query}", download=False)["entries"]:
                        found.setdefault(video["id"], video)
    except yt_dlp.utils.DownloadError as e:
        raise Problem(str(e).removeprefix("ERROR: ")) from e
    return [
        v for v in found.values()
        if MIN_MINUTES * 60 <= (v.get("duration") or 0) <= MAX_MINUTES * 60
        and title_fits(v.get("title") or "", raga) and not find_saved(output_dir, v["id"])
    ]


def read_choice(text: str, count: int) -> list[int]:
    """Numbers such as "1 3 5-7", counted from 1."""
    chosen = []
    for part in text.replace(",", " ").split():
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        first, last = (int(match[1]), int(match[2] or match[1])) if match else (0, 0)
        if not 1 <= first <= last <= count:
            raise ValueError(part)
        chosen += range(first, last + 1)
    return list(dict.fromkeys(chosen))


def choose_videos(raga: str, output_dir: Path) -> list[str]:
    print(f"Searching YouTube for {raga}...", flush=True)
    videos = search(raga, output_dir)
    if not videos:
        print("Nothing suitable found. Try another spelling, or paste links instead.")
        return []
    for i, v in enumerate(videos, 1):
        seconds = int(v["duration"])
        print(f"{i:3}. {v['title']}\n     {v.get('channel') or v.get('uploader') or '?'}, {seconds // 60}:{seconds % 60:02d}   https://youtu.be/{v['id']}")
    print("\nPick different singers, and only songs you know are in this raga.")
    while True:
        try:
            answer = input("Numbers to download, such as 1 3 5 (Enter for none): ")
            return [f"https://www.youtube.com/watch?v={videos[i - 1]['id']}" for i in read_choice(answer, len(videos))]
        except EOFError:
            return []
        except ValueError as e:
            print(f"'{e}' is not a number from 1 to {len(videos)}.")


def find_saved(output_dir: Path, video_id: str) -> Path | None:
    return next((p for p in output_dir.glob("*.wav") if p.stem.endswith(f"[{video_id}]")), None)


def note_download(output_dir: Path, row: dict) -> None:
    path = output_dir / "downloads.csv"
    new = not path.exists()
    # The BOM on a new file lets Excel show Indian scripts properly.
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def save_audio(link: str, output_dir: Path) -> tuple[Path, bool]:
    """Returns the WAV file and whether it was downloaded now."""
    import imageio_ffmpeg
    import yt_dlp

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".download_") as tmp:
        options = {
            "format": "bestaudio/best",
            "outtmpl": str(Path(tmp) / "audio.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "ffmpeg_location": ffmpeg,
            "js_runtimes": {"deno": {}, "node": {}},
        }
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(link, download=False, process=False)
                if info.get("_type") == "url":  # e.g. a playlist link that names one video
                    info = ydl.extract_info(info["url"], download=False, process=False)
                if info.get("_type", "video") != "video":
                    raise Problem("this is a playlist or channel. Paste the link of each video instead")
                if info.get("live_status") in ("is_live", "is_upcoming"):
                    raise Problem("this is a live stream that hasn't finished")
                saved = find_saved(output_dir, info["id"])
                if saved:
                    return saved, False
                seconds = info.get("duration") or 0
                print(f"  {info['title']} ({seconds // 60}:{seconds % 60:02d})", flush=True)
                ydl.process_ie_result(info, download=True)
        except yt_dlp.utils.DownloadError as e:
            raise Problem(str(e).removeprefix("ERROR: ")) from e

        downloaded = next(Path(tmp).glob("audio.*"), None)
        if downloaded is None:
            raise Problem("nothing was downloaded")
        title = yt_dlp.utils.sanitize_filename(info["title"])[:80].strip(" .")
        target = output_dir / f"{title} [{info['id']}].wav"
        wav = Path(tmp) / "finished.wav"
        # One channel is all the raga finder uses, and it halves the size.
        done = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-i", str(downloaded), "-vn", "-ac", "1", "-ar", "44100", str(wav)],
            capture_output=True, text=True, errors="replace",
        )
        if done.returncode:
            raise Problem(f"the audio could not be converted: {done.stderr.strip()[-300:]}")
        wav.replace(target)

    note_download(output_dir, {
        "file": target.name, "title": info["title"], "channel": info.get("channel") or info.get("uploader") or "",
        "minutes": round(seconds / 60, 1), "link": f"https://www.youtube.com/watch?v={info['id']}",
    })
    return target, True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Save the audio of YouTube videos as WAV files.")
    parser.add_argument("links", nargs="*", help="YouTube links, in quotes. Leave out to paste them")
    parser.add_argument("--raga", help="search YouTube for this raga and choose from a list")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="folder to save in (default: data/raw/youtube)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if args.raga is not None:
        if args.links:
            parser.error("give links or --raga, not both")
        if not plain_words(args.raga):
            parser.error("--raga needs a raga name")
        try:
            links = choose_videos(args.raga, args.output)
        except Problem as e:
            print(f"The search failed: {e}")
            return 1
        if not links:
            return 0
    else:
        links = list(dict.fromkeys(args.links or ask_for_links()))
    if not links:
        print("No links given.")
        return 1
    args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, link in enumerate(links, 1):
        print(f"[{i}/{len(links)}] {link}", flush=True)
        try:
            path, new = save_audio(link, args.output)
            print(f"  {'Saved' if new else 'Already have'}: {path.name}")
        except Problem as e:
            failed.append(link)
            print(f"  Failed: {e}")
    print(f"\n{len(links) - len(failed)} of {len(links)} ready in {args.output}")
    if failed:
        print("Not saved:\n  " + "\n  ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
