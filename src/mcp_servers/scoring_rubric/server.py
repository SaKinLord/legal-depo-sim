"""scoring-rubric MCP server — standardized scoring for the Mentor agent.

Exposes three tools for post-session evaluation:
  - get_rubric: retrieve scoring criteria by practice area
  - compute_score: calculate scores from a transcript
  - generate_feedback: produce structured feedback from scores

Scoring rubrics are stored in-memory as static definitions for three
practice areas: litigation, corporate, and IP. Each rubric defines
four dimensions with weighted criteria.
"""

from __future__ import annotations

import asyncio
import json

import structlog
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

logger = structlog.get_logger()

app = Server("scoring-rubric")


# ------------------------------------------------------------------
# Scoring rubrics — static dataset by practice area
# ------------------------------------------------------------------


RUBRICS: dict[str, dict] = {
    "litigation": {
        "rubric_id": "litigation",
        "name": "General Litigation",
        "dimensions": {
            "question_clarity": {
                "weight": 0.25,
                "description": "Questions are clear, concise, and single-issue",
                "criteria": [
                    "One fact per question",
                    "No compound questions",
                    "Plain language, no legalese overuse",
                    "Logical progression of topics",
                ],
            },
            "evidence_extraction": {
                "weight": 0.30,
                "description": "Successfully extracts relevant facts from witness",
                "criteria": [
                    "Elicits admissions supporting case theory",
                    "Pins witness to specific facts, dates, documents",
                    "Uses exhibits effectively",
                    "Closes escape routes for evasive answers",
                ],
            },
            "objection_handling": {
                "weight": 0.20,
                "description": "Responds appropriately to objections",
                "criteria": [
                    "Rephrases sustained objections effectively",
                    "Does not repeat objectionable question forms",
                    "Understands basis of objection",
                    "Maintains composure and pace",
                ],
            },
            "witness_control": {
                "weight": 0.25,
                "description": "Maintains control of the examination",
                "criteria": [
                    "Does not allow narrative answers",
                    "Redirects evasive responses",
                    "Controls pacing and topic transitions",
                    "Uses leading questions appropriately on cross",
                ],
            },
        },
    },
    "corporate": {
        "rubric_id": "corporate",
        "name": "Corporate / Transactional",
        "dimensions": {
            "question_clarity": {
                "weight": 0.25,
                "description": "Questions target specific corporate actions",
                "criteria": [
                    "References specific documents and dates",
                    "Addresses corporate authority and roles",
                    "Clear chain of custody for decisions",
                    "Distinguishes corporate vs personal knowledge",
                ],
            },
            "evidence_extraction": {
                "weight": 0.30,
                "description": "Extracts facts about corporate decision-making",
                "criteria": [
                    "Establishes who made key decisions",
                    "Documents timeline of events",
                    "Identifies relevant communications",
                    "Establishes duty and breach elements",
                ],
            },
            "objection_handling": {
                "weight": 0.20,
                "description": "Handles privilege and scope objections",
                "criteria": [
                    "Navigates attorney-client privilege claims",
                    "Addresses work product doctrine",
                    "Handles scope of deposition notice",
                    "Responds to form objections",
                ],
            },
            "witness_control": {
                "weight": 0.25,
                "description": "Controls corporate representative testimony",
                "criteria": [
                    "Distinguishes personal vs corporate knowledge",
                    "Handles 'I need to check with counsel' responses",
                    "Manages multi-topic 30(b)(6) designations",
                    "Controls verbose corporate witnesses",
                ],
            },
        },
    },
    "ip": {
        "rubric_id": "ip",
        "name": "Intellectual Property",
        "dimensions": {
            "question_clarity": {
                "weight": 0.25,
                "description": "Questions address technical and IP concepts clearly",
                "criteria": [
                    "Correctly uses technical terminology",
                    "Breaks complex technical concepts into steps",
                    "Distinguishes prior art from claimed invention",
                    "Addresses claim elements methodically",
                ],
            },
            "evidence_extraction": {
                "weight": 0.30,
                "description": "Extracts facts about invention and infringement",
                "criteria": [
                    "Establishes conception and reduction to practice",
                    "Documents prior art knowledge",
                    "Pins down technical design choices",
                    "Identifies access and copying evidence",
                ],
            },
            "objection_handling": {
                "weight": 0.20,
                "description": "Handles technical and expert objections",
                "criteria": [
                    "Navigates trade secret privilege claims",
                    "Addresses expert opinion foundation",
                    "Handles relevance objections on prior art",
                    "Responds to competence objections",
                ],
            },
            "witness_control": {
                "weight": 0.25,
                "description": "Controls technical expert testimony",
                "criteria": [
                    "Prevents expert from lecturing",
                    "Forces yes/no on technical admissions",
                    "Controls scope of expert opinion",
                    "Manages highly technical witnesses",
                ],
            },
        },
    },
}


# ------------------------------------------------------------------
# Tool definitions
# ------------------------------------------------------------------


@app.list_tools()
async def list_tools() -> list[Tool]:
    """Register available tools with their JSON Schema inputs."""
    return [
        Tool(
            name="get_rubric",
            description=(
                "Retrieve the scoring rubric for a practice area. "
                "Returns dimensions, weights, and criteria."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "practice_area": {
                        "type": "string",
                        "description": ("Practice area: litigation, corporate, ip"),
                    },
                },
                "required": ["practice_area"],
            },
        ),
        Tool(
            name="compute_score",
            description=(
                "Compute weighted scores from per-dimension ratings. "
                "Input raw scores (0-10) per dimension, returns weighted "
                "overall score."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "practice_area": {
                        "type": "string",
                        "description": "Practice area for weight lookup",
                    },
                    "raw_scores": {
                        "type": "object",
                        "description": (
                            "Per-dimension scores (0-10): "
                            "question_clarity, evidence_extraction, "
                            "objection_handling, witness_control"
                        ),
                        "properties": {
                            "question_clarity": {"type": "number"},
                            "evidence_extraction": {"type": "number"},
                            "objection_handling": {"type": "number"},
                            "witness_control": {"type": "number"},
                        },
                        "required": [
                            "question_clarity",
                            "evidence_extraction",
                            "objection_handling",
                            "witness_control",
                        ],
                    },
                },
                "required": ["practice_area", "raw_scores"],
            },
        ),
        Tool(
            name="generate_feedback",
            description=(
                "Generate structured feedback from scores. Returns "
                "strengths, improvements, and a summary suitable for "
                "the Mentor agent's structured JSON output."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "practice_area": {
                        "type": "string",
                        "description": "Practice area for criteria lookup",
                    },
                    "raw_scores": {
                        "type": "object",
                        "description": "Per-dimension scores (0-10)",
                        "properties": {
                            "question_clarity": {"type": "number"},
                            "evidence_extraction": {"type": "number"},
                            "objection_handling": {"type": "number"},
                            "witness_control": {"type": "number"},
                        },
                        "required": [
                            "question_clarity",
                            "evidence_extraction",
                            "objection_handling",
                            "witness_control",
                        ],
                    },
                },
                "required": ["practice_area", "raw_scores"],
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
        "get_rubric": _handle_get_rubric,
        "compute_score": _handle_compute_score,
        "generate_feedback": _handle_generate_feedback,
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


async def _handle_get_rubric(args: dict) -> list[TextContent]:
    """Return a practice area's scoring rubric."""
    practice_area = args["practice_area"].lower().strip()
    rubric = RUBRICS.get(practice_area)

    if rubric is None:
        return [
            _error(
                f"Unknown practice area: {practice_area}. Available: "
                f"{', '.join(sorted(RUBRICS.keys()))}",
                "NOT_FOUND",
            )
        ]

    logger.info("get_rubric", practice_area=practice_area)
    return [TextContent(type="text", text=json.dumps(rubric))]


async def _handle_compute_score(args: dict) -> list[TextContent]:
    """Compute weighted overall score from raw dimension scores."""
    practice_area = args["practice_area"].lower().strip()
    raw_scores = args["raw_scores"]

    rubric = RUBRICS.get(practice_area)
    if rubric is None:
        return [
            _error(
                f"Unknown practice area: {practice_area}",
                "NOT_FOUND",
            )
        ]

    dimensions = rubric["dimensions"]
    weighted_scores = {}
    overall = 0.0

    for dim_name, dim_config in dimensions.items():
        score = float(raw_scores.get(dim_name, 0.0))
        score = max(0.0, min(10.0, score))
        weight = dim_config["weight"]
        weighted = score * weight
        weighted_scores[dim_name] = round(score, 2)
        overall += weighted

    response = {
        "practice_area": practice_area,
        "raw_scores": weighted_scores,
        "overall": round(overall, 2),
        "max_possible": 10.0,
    }

    logger.info("compute_score", practice_area=practice_area, overall=overall)
    return [TextContent(type="text", text=json.dumps(response))]


async def _handle_generate_feedback(args: dict) -> list[TextContent]:
    """Generate structured feedback from scores."""
    practice_area = args["practice_area"].lower().strip()
    raw_scores = args["raw_scores"]

    rubric = RUBRICS.get(practice_area)
    if rubric is None:
        return [
            _error(
                f"Unknown practice area: {practice_area}",
                "NOT_FOUND",
            )
        ]

    dimensions = rubric["dimensions"]
    strengths = []
    improvements = []

    for dim_name, dim_config in dimensions.items():
        score = float(raw_scores.get(dim_name, 0.0))
        label = dim_name.replace("_", " ").title()

        if score >= 7.0:
            strengths.append(
                {
                    "dimension": dim_name,
                    "label": label,
                    "score": round(score, 2),
                    "note": f"Strong performance in {dim_config['description'].lower()}",
                }
            )
        elif score < 5.0:
            improvements.append(
                {
                    "dimension": dim_name,
                    "label": label,
                    "score": round(score, 2),
                    "note": f"Focus on: {dim_config['description'].lower()}",
                    "criteria": dim_config["criteria"][:2],
                }
            )

    response = {
        "practice_area": practice_area,
        "strengths": strengths,
        "improvements": improvements,
        "summary": (
            f"Identified {len(strengths)} strength(s) and "
            f"{len(improvements)} area(s) for improvement."
        ),
    }

    logger.info(
        "generate_feedback",
        practice_area=practice_area,
        strengths=len(strengths),
        improvements=len(improvements),
    )
    return [TextContent(type="text", text=json.dumps(response))]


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
    """Run the scoring-rubric MCP server via stdio transport."""
    logger.info("scoring_rubric_server_starting")

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
