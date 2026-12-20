"""Download the English Wikipedia articles listed in config/sources.yaml.

Uses the MediaWiki API (action=parse), one request per article, NOT a full dump.
The rendered HTML is stored (tables and infoboxes included; the plain-text
"extracts" API would drop the tables that hold champions, records and results).
HTML -> text conversion happens at ingestion time (src/ingestion/wiki_html.py).

Output:
    data/corpus/wikipedia/html/<Title>.html
    data/corpus/wikipedia/manifest.json   (title, URL, revision id, download date, collections)

Usage:
    python -m scripts.download_wikipedia
    python -m scripts.download_wikipedia --only "Lando Norris" "McLaren"   # refresh some articles
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import settings  # noqa: E402
from src.ingestion.sources import wikipedia_articles, wikipedia_config  # noqa: E402

WIKI_DIR_NAME = "wikipedia"
PAGE_URL = "https://en.wikipedia.org/wiki/"


def safe_name(title: str) -> str:
    """File-system safe file name for a title (Windows forbids <>:"/\\|?*)."""
    keep = "".join(c if c.isalnum() or c in " ._-()'" else "_" for c in title)
    return keep.strip().replace(" ", "_")


def page_url(title: str) -> str:
    return PAGE_URL + urllib.parse.quote(title.replace(" ", "_"), safe="()'_,-.")


def fetch_article(api_url: str, title: str, user_agent: str) -> dict:
    params = {
        "action": "parse",
        "page": title,
        "prop": "text|revid|displaytitle",
        "redirects": "1",
        "disableeditsection": "1",
        "disabletoc": "1",
        "format": "json",
        "formatversion": "2",
    }
    url = f"{api_url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (https API URL from config)
        data = json.loads(response.read().decode("utf-8"))
    if "error" in data:
        raise LookupError(data["error"].get("info", "unknown error"))
    return data["parse"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="re-download only these titles (others are kept)")
    args = parser.parse_args()

    cfg = wikipedia_config()
    articles = wikipedia_articles()
    out_dir = settings.corpus_dir / WIKI_DIR_NAME
    html_dir = out_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    old = {m["title"]: m for m in json.loads(manifest_path.read_text(encoding="utf-8"))} if manifest_path.exists() else {}

    today = date.today().isoformat()
    manifest, failed = [], []
    for i, article in enumerate(articles, start=1):
        if args.only and article.title not in args.only and article.title in old:
            entry = old[article.title] | {"collections": article.collections, "max_chars": article.max_chars}
            manifest.append(entry)
            continue
        print(f"[{i}/{len(articles)}] {article.title}", flush=True)
        try:
            parsed = fetch_article(cfg["api_url"], article.title, cfg["user_agent"])
        except Exception as exc:  # noqa: BLE001
            print(f"   ! failed: {exc}")
            failed.append(article.title)
            continue
        resolved = parsed.get("title", article.title)
        file_name = safe_name(resolved) + ".html"
        (html_dir / file_name).write_text(parsed["text"], encoding="utf-8")
        manifest.append({
            "doc_id": "wiki/" + resolved.replace(" ", "_"),
            "title": article.title,
            "resolved_title": resolved,
            "url": page_url(resolved),
            "revid": parsed.get("revid"),
            "downloaded": today,
            "collections": article.collections,
            "max_chars": article.max_chars,
            "file": file_name,
        })
        if resolved != article.title:
            print(f"   (redirected to '{resolved}')")
        time.sleep(0.3)  # be polite to the API

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(manifest)} articles to {out_dir}")
    if failed:
        print("WARNING: these titles failed (check the spelling in config/sources.yaml):")
        for title in failed:
            print(f"   - {title}")


if __name__ == "__main__":
    main()
