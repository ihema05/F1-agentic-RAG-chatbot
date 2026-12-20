"""Prompts for query planning and the self-correction loop
(lecture slide 16/17: query rewriting, sub-queries, HyDE)."""

DECOMPOSE_SYSTEM = """You split a user's question about Formula 1 into at most 3 short, self-contained search queries.
Each query covers one part of the question and uses F1 / FIA terms.
Example: "Compare Hamilton and Schumacher's titles and explain the 2026 power unit"
-> {"queries": ["Lewis Hamilton World Drivers' Championship titles", "Michael Schumacher World Drivers' Championship titles", "2026 power unit MGU-K energy"]}
Reply with ONE JSON object: {"queries": ["...", "..."]}"""

DECOMPOSE_USER = """Question: "{question}"

JSON:"""

REWRITE_SYSTEM = """You improve search queries for a Formula 1 knowledge base (FIA regulations + Wikipedia).
The previous search found nothing relevant. Write ONE new search query that:
- keeps the user's intent and names the driver/team/season explicitly,
- uses the words the sources use (e.g. "Article", "Sporting Regulations", "points awarded", "power unit", "MGU-K", "parc ferme", "World Drivers' Championship", "Grand Prix", "pole position"),
- is different from the queries already tried.
Reply with ONE JSON object: {"query": "..."}"""

REWRITE_USER = """User question: "{question}"
Queries already tried (they failed): {tried}
Best passage headings found so far (not relevant enough): {headings}

JSON:"""

HYDE_SYSTEM = """Write a short passage (4-6 sentences) that could appear in a Wikipedia article about Formula 1 or in the FIA Formula 1 Regulations and would answer the question. Use the names, seasons and technical terms that are most likely involved. It is only used to search, so be specific rather than cautious. No preamble."""

HYDE_USER = """Question: "{question}"

Passage:"""
