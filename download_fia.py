"""Download the official FIA Formula 1 Regulations PDFs (Sections A-E) for one season.

The FIA lists every issue of every section on
    https://www.fia.com/regulation/category/110   (+ ?page=1, ?page=2, ...)
with titles such as
    "FIA 2026 F1 Regulations - Section B [Sporting] - Iss 09 - 2026-10-01".
This script scans those pages, keeps the requested season, picks the LATEST issue of
each section listed in config/sources.yaml and saves:
    data/corpus/fia/fia_<season>_section_<X>_iss<NN>.pdf
    data/corpus/fia/manifest.json     (section, issue, issue date, URL, download date, pages)

Usage:
    python -m scripts.download_fia                 # download
    python -m scripts.download_fia --dry-run       # only show which issues would be used
    python -m scripts.download_fia --from-dir C:\\Users\\me\\Downloads\\fia_pdfs
        (offline / if fia.com blocks scripts: download the PDFs in a browser, keep the
         original file names, and point --from-dir at the folder)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import settings  # noqa: E402
from src.ingestion.sources import fia_config, season as config_season  # noqa: E402

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JARVIS-F1-RAG/1.0 (course project)"
FIA_DIR_NAME = "fia"

_TITLE = re.compile(
    r"FIA\s+(?P<season>\d{4})\s+F(?:1|ormula\s*1)\s+Regulations\s*[-–]\s*Section\s+(?P<section>[A-Z])\s*"
    r"\[(?P<name>[^\]]+)\]\s*[-–]?\s*Iss(?:ue)?\.?\s*0*(?P<issue>\d+)\s*[-–]?\s*(?P<date>\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_FILENAME = re.compile(
    r"fia_(?P<season>\d{4})_f(?:1|ormula_1)_regulations_-_section_(?P<section>[a-z])_(?P<name>.+?)_?-?_?"
    r"iss_?0*(?P<issue>\d+)_?-?_?(?P<date>\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)


def parse_fia_title(text: str) -> dict | None:
    """Parse a listing title or a PDF file name into season/section/issue/date."""
    text = unquote(text or "").strip()
    match = _TITLE.search(text) or _FILENAME.search(Path(urlparse(text).path).name.lower() or text.lower())
    if not match:
        return None
    name = re.sub(r"[_\s-]+", " ", match.group("name")).strip(" -_").title()
    return {
        "season": int(match.group("season")),
        "section": match.group("section").upper(),
        "name": name,
        "issue": int(match.group("issue")),
        "issue_date": match.group("date"),
    }


def parse_listing(html: str, base_url: str) -> list[dict]:
    """All regulation PDF links on one listing page: [{title, url, season, section, issue, issue_date}]."""
    from bs4 import BeautifulSoup

    found = []
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        if not urlparse(href).path.lower().endswith(".pdf"):
            continue
        title = " ".join(a.get_text(" ", strip=True).split())
        info = parse_fia_title(title) or parse_fia_title(href)
        if info:
            found.append({"title": title or Path(urlparse(href).path).name, "url": href, **info})
    return found


def pick_latest(entries: list[dict], season: int, sections: list[str]) -> dict[str, dict]:
    """Latest issue (highest number, then newest date) per requested section."""
    best: dict[str, dict] = {}
    for e in entries:
        if e["season"] != season or e["section"] not in sections:
            continue
        current = best.get(e["section"])
        if current is None or (e["issue"], e["issue_date"]) > (current["issue"], current["issue_date"]):
            best[e["section"]] = e
    return best


def fetch(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (https URLs from config)
        return response.read()


def scan_listing(category_url: str, max_pages: int, season: int) -> list[dict]:
    entries: list[dict] = []
    seen_season = False
    for page in range(max_pages):
        url = category_url if page == 0 else f"{category_url}?page={page}"
        print(f"  reading {url}")
        try:
            html = fetch(url).decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            print(f"  ! could not read {url}: {exc}")
            break
        page_entries = parse_listing(html, url)
        if not page_entries:
            break
        entries += page_entries
        has_season = any(e["season"] == season for e in page_entries)
        seen_season = seen_season or has_season
        if seen_season and not has_season:
            break  # we are past the requested season's block
        time.sleep(0.5)
    return entries


def pdf_pages(path: Path) -> int:
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:  # noqa: BLE001
        return 0


def target_name(season: int, section: str, issue: int) -> str:
    return f"fia_{season}_section_{section}_iss{issue:02d}.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="list the chosen issues without downloading")
    parser.add_argument("--from-dir", type=Path, help="use PDFs already downloaded into this folder")
    args = parser.parse_args()

    cfg = fia_config()
    season = config_season()
    sections = list(cfg["sections"])
    out_dir = settings.corpus_dir / FIA_DIR_NAME
    today = date.today().isoformat()

    if args.from_dir:
        entries = []
        for pdf in sorted(args.from_dir.glob("*.pdf")):
            info = parse_fia_title(pdf.name)
            if info:
                entries.append({"title": pdf.stem, "url": "", "local": str(pdf), **info})
            else:
                print(f"  ? skipped {pdf.name} (file name not recognised)")
    else:
        print(f"Scanning {cfg['category_url']} for {season} regulations ...")
        entries = scan_listing(cfg["category_url"], int(cfg.get("max_pages", 10)), season)

    chosen = pick_latest(entries, season, sections)
    missing = [s for s in sections if s not in chosen]
    print(f"\nLatest {season} issues found:")
    for s in sections:
        e = chosen.get(s)
        print(f"  Section {s} ({cfg['sections'][s]}): " + (f"Iss {e['issue']:02d} - {e['issue_date']}" if e else "NOT FOUND"))
    if args.dry_run:
        return
    if not chosen:
        sys.exit("No regulation PDFs found. If fia.com blocks scripts, download them in a browser and use --from-dir.")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    manifest = []
    for s in sections:
        e = chosen.get(s)
        if not e:
            continue
        path = out_dir / target_name(season, s, e["issue"])
        if e.get("local"):
            shutil.copyfile(e["local"], path)
        else:
            print(f"Downloading Section {s} Iss {e['issue']:02d} ...")
            path.write_bytes(fetch(e["url"], timeout=180))
            time.sleep(0.5)
        manifest.append({
            "doc_id": f"fia/{s}",
            "section": s,
            "section_name": cfg["sections"][s],
            "season": season,
            "issue": e["issue"],
            "issue_date": e["issue_date"],
            "title": e["title"],
            "url": e["url"],
            "file": path.name,
            "downloaded": today,
            "pages": pdf_pages(path),
            "collection": cfg["collection"],
        })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    total = sum(m["pages"] for m in manifest)
    print(f"\nSaved {len(manifest)} PDFs ({total} pages) to {out_dir}")
    if missing:
        print(f"WARNING: no {season} issue found for section(s) {', '.join(missing)}")


if __name__ == "__main__":
    main()
