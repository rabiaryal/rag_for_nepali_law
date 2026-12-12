"""Query router: decides *how* a question should be answered before retrieval.

Routes:
    law_lookup    one focused search (optionally restricted to the laws named in the query)
    multi_doc     needs evidence from several laws/sections -> decompose into sub-queries
    out_of_scope  not about Nepali law at all -> refuse without retrieval
    chitchat      greeting / thanks / meta -> refuse politely without retrieval

Deterministic rules run first (free, instant, testable): greetings, named laws,
explicit "Article 17" / "धारा १७" references. Only questions the rules cannot
settle spend one small LLM call. Any router failure degrades to ``law_lookup``
so the router can never make the system less available.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from nepal_law_rag.generation.llm import LLMClient, LLMResult

logger = logging.getLogger(__name__)


class Route(StrEnum):
    LAW_LOOKUP = "law_lookup"
    MULTI_DOC = "multi_doc"
    OUT_OF_SCOPE = "out_of_scope"
    CHITCHAT = "chitchat"


@dataclass
class SectionRef:
    """An explicit pointer such as ``Article 17`` (doc inferred from the query if possible)."""

    section: str
    doc_id: str | None = None


@dataclass
class RouteDecision:
    route: Route
    doc_ids: list[str] = field(default_factory=list)
    section_refs: list[SectionRef] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    reason: str = ""
    method: str = "rules"  # rules | llm | fallback
    usage: LLMResult | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route.value,
            "doc_ids": self.doc_ids,
            "section_refs": [{"section": r.section, "doc_id": r.doc_id} for r in self.section_refs],
            "sub_queries": self.sub_queries,
            "reason": self.reason,
            "method": self.method,
        }


# Substrings (lower-cased) that identify each law in a question, Nepali and English.
DOC_ALIASES: dict[str, tuple[str, ...]] = {
    "constitution_2015_ne": ("constitution", "संविधान", "article"),
    "labour_act_2074_ne": ("labour act", "labor act", "labour law", "श्रम ऐन", "श्रम कानून"),
    "consumer_protection_act_2075_ne": ("consumer protection", "उपभोक्ता"),
    "muluki_civil_code_2074_ne": ("civil code", "देवानी", "muluki ain"),
    "muluki_criminal_code_2074_ne": ("criminal code", "अपराध संहिता", "फौजदारी"),
    "right_to_information_act_2064_ne": ("right to information", "सूचनाको हक", "rti"),
    "electronic_transactions_act_2063_ne": (
        "electronic transaction",
        "इलेक्ट्रोनिक",
        "विद्युतीय",
        "cyber",
    ),
}
# "article" alone is a weak signal (only the Constitution uses articles in this corpus),
# so it only counts when followed by a number — handled in ``detect_docs``.
_WEAK_ALIASES = {"article"}

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_SECTION_RE = re.compile(
    r"(?:article|section|sec\.?|धारा|दफा)\s*[-:]?\s*([0-9०-९]{1,3})(?![0-9०-९])",
    re.IGNORECASE,
)
_CHITCHAT_RE = re.compile(
    r"^\s*(hi|hello|hey|namaste|namaskar|thanks|thank you|good (morning|evening|afternoon)|"
    r"who are you|what can you do|help|नमस्ते|नमस्कार|धन्यवाद|तपाईं को हुनुहुन्छ)\W*$",
    re.IGNORECASE,
)


def _alias_in(alias: str, lowered: str) -> bool:
    """Latin aliases need word boundaries ("rti" must not match "overtime"/"article");
    Devanagari has no \\b semantics worth relying on, so plain substring is used there."""
    if alias.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lowered) is not None
    return alias in lowered


def detect_docs(question: str) -> list[str]:
    lowered = question.lower()
    found: list[str] = []
    for doc_id, aliases in DOC_ALIASES.items():
        for alias in aliases:
            if alias in _WEAK_ALIASES:
                if re.search(rf"(?<![a-z]){alias}\s*[0-9०-९]", lowered):
                    found.append(doc_id)
                    break
                continue
            if _alias_in(alias, lowered):
                found.append(doc_id)
                break
    return found


def extract_section_refs(question: str, docs: list[str]) -> list[SectionRef]:
    """Find explicit section numbers; attach the doc only when it is unambiguous."""
    doc = docs[0] if len(docs) == 1 else None
    seen: set[str] = set()
    refs: list[SectionRef] = []
    for match in _SECTION_RE.finditer(question):
        number = match.group(1).translate(_DEVANAGARI_DIGITS)
        if number in seen:
            continue
        seen.add(number)
        refs.append(SectionRef(section=number, doc_id=doc))
    return refs


ROUTER_SYSTEM_PROMPT = """\
You route questions for a legal assistant that knows ONLY these Nepali laws: \
Constitution of Nepal 2015, Labour Act 2074, Consumer Protection Act 2075, Muluki Civil \
Code 2074, Muluki Criminal Code 2074, Right to Information Act 2064, Electronic \
Transactions Act 2063.

Classify the user's question into exactly one route:
- "law_lookup": anything a search of those laws could plausibly answer. This INCLUDES \
questions about Nepal's government, institutions, elections, courts, officials, rights, \
crimes, work, consumers, information access or electronic transactions even when no law is \
named (e.g. "How is the President elected?" is law_lookup: the Constitution covers it).
- "multi_doc": the answer needs evidence from several laws, or several separate facts, \
or a comparison. Provide 2-3 self-contained "sub_queries" in the question's language.
- "out_of_scope": clearly unrelated to Nepal's legal or governmental system (weather, \
sports, coding, prices, recipes, other countries' law...).
- "chitchat": greeting, thanks, or questions about the assistant itself.

When unsure between law_lookup and out_of_scope, choose law_lookup: a wasted search is \
cheap, wrongly refusing a real legal question is not.

Reply with ONLY compact JSON: {"route": "...", "sub_queries": [], "reason": "<=12 words"}.
"""


class QueryRouter:
    def __init__(self, llm: LLMClient | None, max_sub_queries: int = 3) -> None:
        self.llm = llm
        self.max_sub_queries = max_sub_queries

    def rules_decision(self, question: str) -> RouteDecision | None:
        """The decision the free rules can make on their own, or None if the LLM is needed."""
        docs = detect_docs(question)
        refs = extract_section_refs(question, docs)

        if _CHITCHAT_RE.match(question):
            return RouteDecision(Route.CHITCHAT, reason="greeting/meta", method="rules")

        # An explicit "Article 17" / named law is unambiguous legal intent: no LLM needed.
        if refs and len(docs) <= 1:
            return RouteDecision(
                Route.LAW_LOOKUP,
                doc_ids=docs,
                section_refs=refs,
                reason="explicit section reference",
                method="rules",
            )

        if self.llm is None:
            return RouteDecision(Route.LAW_LOOKUP, doc_ids=docs, section_refs=refs, method="rules")
        return None

    def route(self, question: str, language: str = "en") -> RouteDecision:
        decided = self.rules_decision(question)
        if decided is not None:
            return decided
        docs = detect_docs(question)
        refs = extract_section_refs(question, docs)
        assert self.llm is not None

        try:
            result = self.llm.generate(system=ROUTER_SYSTEM_PROMPT, user=question)
            data = _parse_json(result.text)
            route = Route(str(data.get("route", "law_lookup")))
            subs = [str(q).strip() for q in data.get("sub_queries", []) if str(q).strip()]
            decision = RouteDecision(
                route,
                doc_ids=docs,
                section_refs=refs,
                sub_queries=subs[: self.max_sub_queries] if route is Route.MULTI_DOC else [],
                reason=str(data.get("reason", ""))[:120],
                method="llm",
                usage=result,
            )
            if decision.route is Route.MULTI_DOC and not decision.sub_queries:
                decision.route = Route.LAW_LOOKUP  # nothing to decompose into
            return decision
        except Exception as exc:
            logger.warning("Router failed (%s); falling back to law_lookup", exc)
            return RouteDecision(
                Route.LAW_LOOKUP,
                doc_ids=docs,
                section_refs=refs,
                reason=f"router error: {type(exc).__name__}",
                method="fallback",
            )


def _parse_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in router output")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("router output is not an object")
    return data
