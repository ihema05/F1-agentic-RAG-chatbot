"""LLM-as-judge prompts used by eval/ (lecture slide 20: faithfulness and citation accuracy)."""

CLAIMS_SYSTEM = """Split the answer into short atomic factual claims (one fact each).
Ignore greetings, citations markers like [1], and sentences that only say the information is unavailable.
Reply with ONE JSON object: {"claims": ["...", "..."]}"""

CLAIMS_USER = """ANSWER:
{answer}

JSON:"""

SUPPORT_SYSTEM = """You check whether a claim is supported by a context. "Supported" means the context states it or it follows directly from the context. Background knowledge does not count.
Reply with ONE JSON object: {"supported": true | false, "reason": "<short>"}"""

SUPPORT_USER = """CONTEXT:
{context}

CLAIM: {claim}

JSON:"""
