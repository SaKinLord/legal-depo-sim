"""rules-of-evidence MCP server — Federal Rules of Evidence lookup.

Exposes three tools for the Opposing Counsel agent:
  - lookup_rule: retrieve a specific rule by number
  - search_rules: semantic search over rule summaries
  - get_objection_basis: map objection type to FRE rule

Rules are stored in-memory as a static dataset (~20 commonly invoked
rules). Semantic search uses all-MiniLM-L6-v2 embeddings on CPU —
no Weaviate dependency.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import structlog
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from src.rag.embedder import get_embedder

logger = structlog.get_logger()

app = Server("rules-of-evidence")


# ------------------------------------------------------------------
# Federal Rules of Evidence — static dataset
# ------------------------------------------------------------------


FEDERAL_RULES: list[dict] = [
    {
        "rule_number": "401",
        "title": "Test for Relevant Evidence",
        "summary": (
            "Evidence is relevant if it has any tendency to make a fact "
            "of consequence more or less probable than it would be "
            "without the evidence."
        ),
    },
    {
        "rule_number": "402",
        "title": "General Admissibility of Relevant Evidence",
        "summary": (
            "Relevant evidence is admissible unless prohibited by the "
            "Constitution, a federal statute, these rules, or other "
            "rules prescribed by the Supreme Court. Irrelevant evidence "
            "is not admissible."
        ),
    },
    {
        "rule_number": "403",
        "title": "Excluding Relevant Evidence for Prejudice",
        "summary": (
            "The court may exclude relevant evidence if its probative "
            "value is substantially outweighed by the danger of unfair "
            "prejudice, confusing the issues, misleading the jury, "
            "undue delay, wasting time, or needlessly presenting "
            "cumulative evidence."
        ),
    },
    {
        "rule_number": "602",
        "title": "Need for Personal Knowledge",
        "summary": (
            "A witness may testify to a matter only if sufficient "
            "evidence is introduced to support a finding that the "
            "witness has personal knowledge of the matter. Evidence to "
            "prove personal knowledge may consist of the witness's own "
            "testimony."
        ),
    },
    {
        "rule_number": "611(a)",
        "title": "Control by the Court",
        "summary": (
            "The court should exercise reasonable control over the mode "
            "and order of examining witnesses and presenting evidence "
            "so as to make those procedures effective for determining "
            "the truth, avoid wasting time, and protect witnesses from "
            "harassment or undue embarrassment."
        ),
    },
    {
        "rule_number": "611(c)",
        "title": "Leading Questions",
        "summary": (
            "Leading questions should not be used on direct examination "
            "except as necessary to develop the witness's testimony. "
            "Ordinarily, the court should allow leading questions on "
            "cross-examination and when a party calls a hostile witness, "
            "an adverse party, or a witness identified with an adverse "
            "party."
        ),
    },
    {
        "rule_number": "612",
        "title": "Writing Used to Refresh a Witness's Memory",
        "summary": (
            "If a witness uses a writing to refresh memory while "
            "testifying or before testifying, an adverse party is "
            "entitled to have the writing produced, to inspect it, to "
            "cross-examine the witness about it, and to introduce any "
            "portion that relates to the witness's testimony."
        ),
    },
    {
        "rule_number": "701",
        "title": "Opinion Testimony by Lay Witnesses",
        "summary": (
            "If a witness is not testifying as an expert, testimony in "
            "the form of an opinion is limited to one that is rationally "
            "based on the witness's perception, helpful to understanding "
            "the testimony or determining a fact in issue, and not based "
            "on scientific, technical, or other specialized knowledge."
        ),
    },
    {
        "rule_number": "702",
        "title": "Testimony by Expert Witnesses",
        "summary": (
            "A witness qualified as an expert by knowledge, skill, "
            "experience, training, or education may testify in the form "
            "of an opinion if the expert's specialized knowledge will "
            "help the trier of fact, the testimony is based on sufficient "
            "facts or data, is the product of reliable principles and "
            "methods, and the expert has reliably applied those methods "
            "to the facts of the case."
        ),
    },
    {
        "rule_number": "801(c)",
        "title": "Hearsay — Definition",
        "summary": (
            "Hearsay is a statement that the declarant does not make "
            "while testifying at the current trial or hearing and is "
            "offered in evidence to prove the truth of the matter "
            "asserted in the statement."
        ),
    },
    {
        "rule_number": "801(d)(1)",
        "title": "Prior Statement by Witness (Not Hearsay)",
        "summary": (
            "A declarant-witness's prior statement is not hearsay if it "
            "is inconsistent with the declarant's testimony and was "
            "given under penalty of perjury, consistent with the "
            "testimony and offered to rebut a charge of fabrication, or "
            "identifies a person as someone the declarant perceived "
            "earlier."
        ),
    },
    {
        "rule_number": "801(d)(2)",
        "title": "Opposing Party's Statement (Not Hearsay)",
        "summary": (
            "An opposing party's statement is not hearsay if it was made "
            "by the party in an individual or representative capacity, "
            "adopted or believed to be true by the party, or made by "
            "the party's agent or employee on a matter within the scope "
            "of that relationship while it existed."
        ),
    },
    {
        "rule_number": "802",
        "title": "The Rule Against Hearsay",
        "summary": (
            "Hearsay is not admissible unless a federal statute, these "
            "rules, or other rules prescribed by the Supreme Court "
            "provide otherwise."
        ),
    },
    {
        "rule_number": "803(1)",
        "title": "Present Sense Impression",
        "summary": (
            "A statement describing or explaining an event or condition, "
            "made while or immediately after the declarant perceived it, "
            "is not excluded by the rule against hearsay regardless of "
            "whether the declarant is available as a witness."
        ),
    },
    {
        "rule_number": "803(2)",
        "title": "Excited Utterance",
        "summary": (
            "A statement relating to a startling event or condition, "
            "made while the declarant was under the stress of excitement "
            "that it caused, is not excluded by the rule against hearsay "
            "regardless of whether the declarant is available."
        ),
    },
    {
        "rule_number": "803(3)",
        "title": "Then-Existing Mental, Emotional, or Physical Condition",
        "summary": (
            "A statement of the declarant's then-existing state of mind "
            "or emotional, sensory, or physical condition is not excluded "
            "by the hearsay rule, but does not include a statement of "
            "memory or belief to prove the fact remembered or believed."
        ),
    },
    {
        "rule_number": "803(6)",
        "title": "Records of a Regularly Conducted Activity",
        "summary": (
            "A record of an act, event, condition, opinion, or diagnosis "
            "is not excluded by the hearsay rule if it was made at or "
            "near the time by someone with knowledge, kept in the course "
            "of a regularly conducted business activity, and making the "
            "record was a regular practice, as shown by a qualified "
            "witness or certification."
        ),
    },
    {
        "rule_number": "804(b)(1)",
        "title": "Former Testimony (Declarant Unavailable)",
        "summary": (
            "If the declarant is unavailable, testimony given at a "
            "prior trial, hearing, or lawful deposition is not excluded "
            "by the hearsay rule if the party against whom it is offered "
            "had an opportunity and similar motive to develop the "
            "testimony by direct, cross-, or redirect examination."
        ),
    },
    {
        "rule_number": "805",
        "title": "Hearsay Within Hearsay",
        "summary": (
            "Hearsay within hearsay is not excluded by the rule against "
            "hearsay if each part of the combined statements conforms "
            "with an exception to the rule."
        ),
    },
    {
        "rule_number": "901(a)",
        "title": "Authenticating or Identifying Evidence",
        "summary": (
            "To satisfy the requirement of authenticating or identifying "
            "an item of evidence, the proponent must produce evidence "
            "sufficient to support a finding that the item is what the "
            "proponent claims it is."
        ),
    },
    {
        "rule_number": "1002",
        "title": "Requirement of the Original (Best Evidence Rule)",
        "summary": (
            "An original writing, recording, or photograph is required "
            "in order to prove its content unless these rules or a "
            "federal statute provides otherwise."
        ),
    },
]

# Index by rule number for fast lookup
_RULES_BY_NUMBER: dict[str, dict] = {r["rule_number"]: r for r in FEDERAL_RULES}


# ------------------------------------------------------------------
# Objection type → FRE rule mapping
# ------------------------------------------------------------------


OBJECTION_TYPES: dict[str, dict] = {
    "leading": {
        "rule_number": "611(c)",
        "title": "Leading Questions",
        "explanation": (
            "Leading questions suggest the answer within the question. "
            "They are generally prohibited on direct examination but "
            "permitted on cross-examination."
        ),
    },
    "hearsay": {
        "rule_number": "802",
        "title": "The Rule Against Hearsay",
        "explanation": (
            "An out-of-court statement offered to prove the truth of "
            "the matter asserted is inadmissible unless an exception "
            "applies under Rules 803, 804, or 807."
        ),
    },
    "relevance": {
        "rule_number": "401",
        "title": "Test for Relevant Evidence",
        "explanation": (
            "The question or evidence lacks any tendency to make a "
            "consequential fact more or less probable."
        ),
    },
    "speculation": {
        "rule_number": "602",
        "title": "Need for Personal Knowledge",
        "explanation": (
            "The witness is being asked to speculate about matters "
            "beyond their personal knowledge or observation."
        ),
    },
    "compound": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
        "explanation": (
            "The question contains multiple distinct questions combined "
            "into one, making it confusing and impossible to answer "
            "clearly."
        ),
    },
    "asked_and_answered": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
        "explanation": (
            "The question has already been asked and answered. Repeating "
            "it wastes time and may be used to harass the witness."
        ),
    },
    "assumes_facts": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
        "explanation": (
            "The question assumes facts that have not been established in evidence."
        ),
    },
    "argumentative": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
        "explanation": (
            "The question is argumentative — it makes an argument "
            "rather than seeking information from the witness."
        ),
    },
    "best_evidence": {
        "rule_number": "1002",
        "title": "Best Evidence Rule",
        "explanation": (
            "The original document should be produced rather than "
            "relying on testimony about its contents."
        ),
    },
    "opinion": {
        "rule_number": "701",
        "title": "Opinion Testimony by Lay Witnesses",
        "explanation": (
            "The witness is being asked to give an opinion that is not "
            "rationally based on their perception or requires "
            "specialized knowledge they do not possess."
        ),
    },
    "prejudicial": {
        "rule_number": "403",
        "title": "Excluding Relevant Evidence for Prejudice",
        "explanation": (
            "The probative value of the evidence is substantially "
            "outweighed by the danger of unfair prejudice."
        ),
    },
}


# ------------------------------------------------------------------
# Semantic search index — built at startup
# ------------------------------------------------------------------


_rule_embeddings: np.ndarray | None = None


def _init_embeddings() -> None:
    """Embed all rule summaries for semantic search."""
    global _rule_embeddings
    model = get_embedder()
    texts = [r["summary"] for r in FEDERAL_RULES]
    _rule_embeddings = model.encode(texts, show_progress_bar=False)
    logger.info("rules_embeddings_ready", count=len(texts))


def _semantic_search(query: str, top_k: int = 3) -> list[dict]:
    """Find rules most similar to the query via cosine similarity.

    Args:
        query: Natural-language search query.
        top_k: Number of results to return.

    Returns:
        List of rule dicts with added 'similarity' score.
    """
    if _rule_embeddings is None:
        _init_embeddings()

    model = get_embedder()
    query_vec = model.encode(query, show_progress_bar=False)

    # Cosine similarity
    norms = np.linalg.norm(_rule_embeddings, axis=1) * np.linalg.norm(query_vec)
    similarities = np.dot(_rule_embeddings, query_vec) / np.maximum(norms, 1e-10)

    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [
        {**FEDERAL_RULES[i], "similarity": round(float(similarities[i]), 4)}
        for i in top_indices
    ]


# ------------------------------------------------------------------
# Tool definitions
# ------------------------------------------------------------------


@app.list_tools()
async def list_tools() -> list[Tool]:
    """Register available tools with their JSON Schema inputs."""
    return [
        Tool(
            name="lookup_rule",
            description=(
                "Look up a Federal Rule of Evidence by number. "
                "Returns the rule title and summary."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "rule_number": {
                        "type": "string",
                        "description": ("FRE rule number, e.g. '802', '611(c)'"),
                    },
                },
                "required": ["rule_number"],
            },
        ),
        Tool(
            name="search_rules",
            description=(
                "Semantic search over Federal Rules of Evidence. "
                "Returns matching rules ranked by relevance."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results (default 3)",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_objection_basis",
            description=(
                "Map an objection type to its Federal Rules of Evidence "
                "basis. Returns rule number and explanation."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "objection_type": {
                        "type": "string",
                        "description": (
                            "Objection type: leading, hearsay, relevance, "
                            "speculation, compound, asked_and_answered, "
                            "assumes_facts, argumentative, best_evidence, "
                            "opinion, prejudicial"
                        ),
                    },
                },
                "required": ["objection_type"],
            },
        ),
    ]


# ------------------------------------------------------------------
# Tool dispatch
# ------------------------------------------------------------------


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Route incoming tool calls to the appropriate handler."""
    handlers = {
        "lookup_rule": _handle_lookup,
        "search_rules": _handle_search,
        "get_objection_basis": _handle_objection_basis,
    }
    handler = handlers.get(name)
    if handler is None:
        return [_error(f"Unknown tool: {name}", "UNKNOWN_TOOL")]
    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("tool_error", tool=name)
        return [_error(str(exc), "INTERNAL_ERROR")]


# ------------------------------------------------------------------
# Handlers
# ------------------------------------------------------------------


async def _handle_lookup(args: dict) -> list[TextContent]:
    """Look up a specific rule by number."""
    rule_number = args["rule_number"]
    rule = _RULES_BY_NUMBER.get(rule_number)

    if rule is None:
        return [
            _error(
                f"Rule {rule_number} not found. Available rules: "
                f"{', '.join(sorted(_RULES_BY_NUMBER.keys()))}",
                "NOT_FOUND",
            )
        ]

    logger.info("lookup_rule", rule_number=rule_number)
    return [TextContent(type="text", text=json.dumps(rule))]


async def _handle_search(args: dict) -> list[TextContent]:
    """Semantic search over rule summaries."""
    query = args["query"]
    top_k = args.get("top_k", 3)

    results = await asyncio.to_thread(_semantic_search, query, top_k)
    logger.info("search_rules", query=query[:80], results=len(results))
    return [TextContent(type="text", text=json.dumps(results))]


async def _handle_objection_basis(args: dict) -> list[TextContent]:
    """Map objection type to FRE basis."""
    objection_type = args["objection_type"].lower().strip()
    basis = OBJECTION_TYPES.get(objection_type)

    if basis is None:
        return [
            _error(
                f"Unknown objection type: {objection_type}. Available: "
                f"{', '.join(sorted(OBJECTION_TYPES.keys()))}",
                "NOT_FOUND",
            )
        ]

    logger.info("get_objection_basis", objection_type=objection_type)
    return [TextContent(type="text", text=json.dumps(basis))]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _error(message: str, code: str) -> TextContent:
    """Build a structured error response."""
    return TextContent(
        type="text",
        text=json.dumps({"error": message, "code": code}),
    )


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


async def main() -> None:
    """Run the rules-of-evidence MCP server via stdio transport."""
    _init_embeddings()  # pre-build search index at startup
    logger.info("rules_of_evidence_server_starting")

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
