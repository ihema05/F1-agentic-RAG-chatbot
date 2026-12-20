"""Download the whole JARVIS knowledge base (both sources) and report its size.

    1. FIA 2026 F1 Regulations, Sections A-E, latest issue each  (scripts/download_fia.py)
    2. English Wikipedia articles listed in config/sources.yaml   (scripts/download_wikipedia.py)

Usage:
    python -m scripts.download_corpus
    python -m scripts.download_corpus --skip-fia          # Wikipedia only
    python -m scripts.download_corpus --skip-wikipedia    # FIA only
    python -m scripts.download_corpus --fia-from-dir C:\\path\\to\\pdfs   (PDFs saved from a browser)

The two scripts can also be run on their own (see their --help).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-fia", action="store_true")
    parser.add_argument("--skip-wikipedia", action="store_true")
    parser.add_argument("--fia-from-dir", help="folder with FIA PDFs downloaded by hand")
    args = parser.parse_args()

    from scripts import download_fia, download_wikipedia

    if not args.skip_fia:
        print("=" * 70 + "\nFIA regulations\n" + "=" * 70)
        sys.argv = ["download_fia"] + (["--from-dir", args.fia_from_dir] if args.fia_from_dir else [])
        try:
            download_fia.main()
        except SystemExit as exc:
            print(f"FIA download did not finish: {exc}")
    if not args.skip_wikipedia:
        print("\n" + "=" * 70 + "\nWikipedia articles\n" + "=" * 70)
        sys.argv = ["download_wikipedia"]
        download_wikipedia.main()

    from src.ingestion.loader import corpus_report, load_documents

    try:
        report = corpus_report(load_documents())
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    print("\nCorpus size:\n" + json.dumps(report, indent=2, ensure_ascii=False))
    if report["total_pages_estimate"] > 1000:
        print("WARNING: more than ~1,000 pages. Lower max_chars or remove articles in config/sources.yaml.")
    print("\nNext step: python -m src.ingestion.ingest")


if __name__ == "__main__":
    main()
