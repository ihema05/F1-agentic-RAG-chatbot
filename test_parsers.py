"""Tests for the two document parsers (FIA PDF text, Wikipedia HTML) and the chunker,
on small synthetic inputs that mimic the real files."""
from __future__ import annotations

import json

from langchain_core.documents import Document

from src.ingestion.chunker import chunk_documents
from src.ingestion.fia_pdf import pdf_to_markdown
from src.ingestion.wiki_html import html_to_markdown

HEADER = "2026 Formula 1 Regulations - Section B: Sporting"
FOOTER = "©2026 Fédération Internationale de l'Automobile Issue 09 – 01 October 2026 Page {n} of 120"


def _page(n: int, body: str) -> str:
    return f"{HEADER}\n{body}\n{FOOTER.format(n=n)}"


FIA_PAGES = [
    _page(1, "CONTENTS\nB1 GENERAL ........ 3\nB1.1 Regulations ........ 3\nB2 LICENCES ........ 4\n"
             "B3 CHAMPIONSHIP EVENTS ........ 5\nB7 POINTS ........ 9"),
    _page(2, "B1 GENERAL\nB1.1 Regulations\nThe FIA will organise the FIA Formula One World Championship\n"
             "which is the property of the FIA.\nB1.1.1 All Competitors shall observe these regulations."),
    _page(3, "B2 LICENCES\nB2.1 All drivers, Competitors and officials participating in the Championship must hold\n"
             "a licence issued by the FIA.\nB3.1 and B3.2 apply to all Competitions."),  # cross-reference, not a heading
    _page(4, "B7 POINTS\nB7.1 Points for the Championship will be awarded as follows:\n"
             "1st: 25 points 2nd: 18 points 3rd: 15 points 4th: 12 points 5th: 10 points\n"
             "B7.2 Sprint points\nThe first eight classified cars in a Sprint Session score points."),
]


def test_fia_pdf_to_markdown_headings_pages_and_cleanup():
    md, pages = pdf_to_markdown(FIA_PAGES, "B", "Section B – Sporting")
    assert md.startswith("# Section B – Sporting")
    assert "Fédération" not in md and "Page" not in md  # running header/footer removed
    assert "........" not in md  # contents page dropped
    assert "## B1 GENERAL { #b1 }" in md
    assert "### B1.1 Regulations { #b1-1 }" in md
    assert "## B7 POINTS { #b7 }" in md and "### B7.2 Sprint points { #b7-2 }" in md
    assert "B1.1.1 All Competitors" in md  # deeper numbers stay in the text
    assert "### B3.1" not in md  # cross-reference at line start was not turned into a heading
    assert pages["b1"] == 2 and pages["b7"] == 4 and pages["b7-2"] == 4
    # a long first sentence becomes a short heading + full body text
    assert "### B2.1 All drivers, Competitors and officials participating in the Championship must ..." in md
    assert "B2.1 All drivers, Competitors and officials participating in the Championship must hold" in md


def test_fia_contents_without_page_numbers_is_discarded():
    toc = _page(1, "B1 GENERAL\nB2 LICENCES\nB3 EVENTS\nB4 ENTRIES")
    md, pages = pdf_to_markdown([toc] + FIA_PAGES[1:], "B", "Section B – Sporting")
    assert md.count("## B1 GENERAL") == 1 and pages["b1"] == 2


WIKI_HTML = """
<div class="mw-parser-output">
<div class="shortdescription">Short description text</div>
<table class="infobox"><tbody>
  <tr><th colspan="2">Lando Norris</th></tr>
  <tr><th>Born</th><td>13 November 1999<br/>Bristol, England</td></tr>
  <tr><th>Team</th><td>McLaren<sup class="reference">[1]</sup></td></tr>
</tbody></table>
<p><b>Lando Norris</b> is a British racing driver who competes in Formula One for McLaren.<sup class="reference">[2]</sup></p>
<div class="mw-heading mw-heading2"><h2 id="Formula_One_career">Formula One career</h2></div>
<p>Norris made his debut at the 2019 Australian Grand Prix.</p>
<h3><span class="mw-headline" id="2025_season">2025 season</span></h3>
<table class="wikitable"><caption>Results</caption>
  <tr><th>Season</th><th>Team</th><th>Wins</th></tr>
  <tr><td rowspan="2">2025</td><td>McLaren</td><td>7</td></tr>
  <tr><td>McLaren (sprint)</td><td>1</td></tr>
</table>
<div class="mw-heading mw-heading2"><h2 id="References">References</h2></div>
<p>This reference text must not appear in the output at all.</p>
<div class="navbox">Navigation box text</div>
</div>"""


def test_wikipedia_html_to_markdown():
    md = html_to_markdown(WIKI_HTML, "Lando Norris", ["References", "External links"])
    assert md.startswith("# Lando Norris")
    assert "Born: 13 November 1999, Bristol, England" in md  # infobox row, <br> kept as comma
    assert "Team: McLaren" in md and "[1]" not in md and "[2]" not in md  # references removed
    assert "## Formula One career { #Formula_One_career }" in md  # new MediaWiki heading markup
    assert "### 2025 season { #2025_season }" in md  # old markup
    assert "Table: Results" in md
    assert "Season: 2025; Team: McLaren; Wins: 7" in md
    assert "Season: 2025; Team: McLaren (sprint); Wins: 1" in md  # rowspan expanded
    assert "must not appear" not in md and "Navigation box" not in md and "Short description" not in md


def test_max_chars_truncates():
    md = html_to_markdown(WIKI_HTML, "Lando Norris", [], max_chars=120)
    assert len(md) < 200 and md.endswith("(Article truncated to keep the corpus small.)")


def test_chunker_on_both_sources():
    fia_md, pages = pdf_to_markdown(FIA_PAGES, "B", "Section B – Sporting")
    docs = [
        Document(page_content=fia_md, metadata={
            "doc_id": "fia/B", "doc_type": "fia", "collection": "fia_rules", "title": "Section B – Sporting",
            "source": "FIA 2026 F1 Regulations – Section B (Sporting)", "url": "https://www.fia.com/b.pdf",
            "issue": 9, "issue_date": "2026-10-01", "anchor_pages": json.dumps(pages)}),
        Document(page_content=html_to_markdown(WIKI_HTML, "Lando Norris", ["References"]), metadata={
            "doc_id": "wiki/Lando_Norris", "doc_type": "wikipedia", "collection": "teams_drivers",
            "title": "Lando Norris", "source": "Wikipedia: Lando Norris",
            "url": "https://en.wikipedia.org/wiki/Lando_Norris", "downloaded": "2026-12-19"}),
    ]
    chunks = chunk_documents(docs, chunk_size=1800, chunk_overlap=200)
    points = next(c for c in chunks if c.metadata["section_key"] == "fia/B#b7-1")
    assert points.metadata["article"] == "B7.1" and points.metadata["page"] == 4
    assert points.metadata["url"] == "https://www.fia.com/b.pdf#page=4"
    assert points.page_content.startswith("[Section B – Sporting > B7 POINTS > B7.1")
    assert "anchor_pages" not in points.metadata  # popped: Chroma metadata must be scalar
    career = next(c for c in chunks if c.metadata["section_key"] == "wiki/Lando_Norris#Formula_One_career")
    assert career.metadata["url"].endswith("#Formula_One_career")
    assert all(isinstance(v, (str, int, float, bool)) for c in chunks for v in c.metadata.values())
    assert len({(c.metadata["collection"], c.metadata["chunk_id"]) for c in chunks}) == len(chunks)
