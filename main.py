"""Raga finder command line:

    python main.py predict <audio file>
    python main.py web
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def models_missing(needs_tonic_finder: bool) -> bool:
    from models.predict import MODEL_PATH, TONIC_MODEL_PATH

    if not MODEL_PATH.exists():
        print("No saved model. Create it with: python src/models/save_model.py", file=sys.stderr)
        return True
    if needs_tonic_finder and not TONIC_MODEL_PATH.exists():
        print("No saved tonic finder. Create it with: python src/models/train_tonic.py, or pass --tonic.", file=sys.stderr)
        return True
    return False


def predict(args) -> int:
    if not args.audio.is_file():
        print(f"File not found: {args.audio}", file=sys.stderr)
        return 1

    # Imported here so --help and simple mistakes don't wait for librosa.
    import soundfile as sf

    from models.predict import predict_file, sa_name, verdict

    if models_missing(needs_tonic_finder=not args.tonic):
        return 1
    try:
        result = predict_file(args.audio, tonic_hz=args.tonic)
    except sf.LibsndfileError as e:
        print(f"Can't read this audio file (try WAV, MP3 or FLAC): {e}", file=sys.stderr)
        return 1

    if not result["ranked"]:
        print("No clear melody found in this file.")
        return 1

    print(verdict(result))
    if result["sa_choices"]:
        for choice in result["sa_choices"]:
            print(f"  If Sa is {sa_name(choice['tonic_hz'])}: {choice['ranked'][0][0]}   (--tonic {choice['tonic_hz']:.1f})")
        print("Run it again with the right --tonic for a sure answer.")
        return 0
    other = result["other_score"]
    for raga, score in result["ranked"][:3]:
        print(f"  {raga:18s}{score:.2f}")
    if other is not None:
        print(f"  {'none of these':18s}{other:.2f}")
    source = "given" if args.tonic else "estimated"
    print(f"Tonic: {result['tonic_hz']:.1f} Hz ({source}), from {result['n_clips']} clip(s)")
    if result["too_short"]:
        print("Note: under about a minute and a half of audio, so the estimated tonic may be wrong. Pass --tonic if you know it.")
    print("Only knows: " + ", ".join(sorted(r for r, _ in result["ranked"])))
    return 0


def web(args) -> int:
    print("Starting...", flush=True)
    import webbrowser

    from web.server import make_server

    if models_missing(needs_tonic_finder=True):
        return 1
    try:
        server = make_server(args.port)
    except OSError:
        print(f"Port {args.port} is in use. The page may already be open at http://127.0.0.1:{args.port}. "
              f"Otherwise try: python main.py web --port {args.port + 1}", file=sys.stderr)
        return 1
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Raga finder is running at {address}\nPress Ctrl+C here to stop it.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()
    return 0


def positive_hz(text: str) -> float:
    value = float(text)
    if not 20 <= value <= 2000:
        raise argparse.ArgumentTypeError("tonic must be between 20 and 2000 Hz")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Identify the raga of a Carnatic recording.")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("predict", help="Predict the raga of an audio file.")
    p.add_argument("audio", type=Path)
    p.add_argument("--tonic", type=positive_hz, help="Tonic (Sa) in Hz, if known. Otherwise estimated.")
    p.set_defaults(run=predict)
    w = commands.add_parser("web", help="Open a page in your browser to upload or record a song.")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--no-browser", action="store_true", help="Don't open the browser.")
    w.set_defaults(run=web)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
