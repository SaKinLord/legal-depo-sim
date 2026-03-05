"""transcript-store MCP server — session transcript persistence.

Exposes three tools for transcript storage and progress tracking:
  - save_transcript: persist a session's transcript, scores, and metadata
  - get_history: retrieve past sessions for a user
  - get_progress_trend: compute score trends across sessions

Transcripts are stored in-memory. Persistent storage can be added
via a service layer if needed.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import structlog
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

logger = structlog.get_logger()

app = Server("transcript-store")

# In-memory transcript storage — keyed by session_id
_transcripts: dict[str, dict] = {}


# ------------------------------------------------------------------
# Tool definitions
# ------------------------------------------------------------------


@app.list_tools()
async def list_tools() -> list[Tool]:
    """Register available tools with their JSON Schema inputs."""
    return [
        Tool(
            name="save_transcript",
            description=(
                "Save a completed session's transcript, scores, and "
                "metadata. Returns the saved session ID."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Unique session identifier",
                    },
                    "user_id": {
                        "type": "string",
                        "description": "User who conducted the session",
                    },
                    "transcript": {
                        "type": "array",
                        "description": "List of transcript entries",
                        "items": {
                            "type": "object",
                            "properties": {
                                "speaker": {"type": "string"},
                                "text": {"type": "string"},
                                "timestamp": {"type": "string"},
                            },
                        },
                    },
                    "scores": {
                        "type": "object",
                        "description": "Session scores by dimension",
                    },
                    "metadata": {
                        "type": "object",
                        "description": (
                            "Additional metadata (case_id, persona_id, "
                            "difficulty, etc.)"
                        ),
                    },
                },
                "required": ["session_id", "user_id", "transcript"],
            },
        ),
        Tool(
            name="get_history",
            description=(
                "Retrieve past session summaries for a user. Returns "
                "session IDs, dates, scores, and turn counts."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "User identifier",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max sessions to return (default 10)",
                        "default": 10,
                    },
                },
                "required": ["user_id"],
            },
        ),
        Tool(
            name="get_progress_trend",
            description=(
                "Compute score trends across a user's sessions. Returns "
                "per-dimension averages and overall trajectory."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "User identifier",
                    },
                },
                "required": ["user_id"],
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
        "save_transcript": _handle_save,
        "get_history": _handle_get_history,
        "get_progress_trend": _handle_progress_trend,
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


async def _handle_save(args: dict) -> list[TextContent]:
    """Persist a session transcript and scores."""
    session_id = args["session_id"]
    user_id = args["user_id"]
    transcript = args["transcript"]
    scores = args.get("scores")
    metadata = args.get("metadata", {})

    record = {
        "session_id": session_id,
        "user_id": user_id,
        "transcript": transcript,
        "scores": scores,
        "metadata": metadata,
        "turn_count": len([t for t in transcript if t.get("speaker") == "user"]),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    _transcripts[session_id] = record

    logger.info(
        "save_transcript",
        session_id=session_id,
        user_id=user_id,
        turns=record["turn_count"],
    )
    return [
        TextContent(
            type="text",
            text=json.dumps(
                {
                    "session_id": session_id,
                    "status": "ok",
                    "turn_count": record["turn_count"],
                }
            ),
        )
    ]


async def _handle_get_history(args: dict) -> list[TextContent]:
    """Retrieve session summaries for a user."""
    user_id = args["user_id"]
    limit = args.get("limit", 10)

    sessions = [t for t in _transcripts.values() if t["user_id"] == user_id]
    sessions.sort(key=lambda s: s.get("saved_at", ""), reverse=True)
    sessions = sessions[:limit]

    summaries = [
        {
            "session_id": s["session_id"],
            "saved_at": s["saved_at"],
            "turn_count": s["turn_count"],
            "scores": s.get("scores"),
            "metadata": s.get("metadata", {}),
        }
        for s in sessions
    ]

    logger.info("get_history", user_id=user_id, sessions=len(summaries))
    return [
        TextContent(
            type="text",
            text=json.dumps({"user_id": user_id, "sessions": summaries}),
        )
    ]


async def _handle_progress_trend(args: dict) -> list[TextContent]:
    """Compute score trends across a user's sessions."""
    user_id = args["user_id"]

    sessions = [
        t for t in _transcripts.values() if t["user_id"] == user_id and t.get("scores")
    ]
    sessions.sort(key=lambda s: s.get("saved_at", ""))

    if not sessions:
        return [
            TextContent(
                type="text",
                text=json.dumps(
                    {
                        "user_id": user_id,
                        "session_count": 0,
                        "trend": "insufficient_data",
                        "dimension_averages": {},
                    }
                ),
            )
        ]

    # Compute per-dimension averages
    dimension_sums: dict[str, float] = {}
    dimension_counts: dict[str, int] = {}

    for session in sessions:
        scores = session.get("scores", {})
        for dim, value in scores.items():
            if isinstance(value, (int, float)):
                dimension_sums[dim] = dimension_sums.get(dim, 0.0) + value
                dimension_counts[dim] = dimension_counts.get(dim, 0) + 1

    averages = {
        dim: round(dimension_sums[dim] / dimension_counts[dim], 2)
        for dim in dimension_sums
    }

    # Determine trend from first half vs second half
    trend = "stable"
    if len(sessions) >= 4:
        mid = len(sessions) // 2
        first_half = sessions[:mid]
        second_half = sessions[mid:]

        first_avg = _overall_avg(first_half)
        second_avg = _overall_avg(second_half)

        if second_avg > first_avg + 0.5:
            trend = "improving"
        elif second_avg < first_avg - 0.5:
            trend = "declining"

    response = {
        "user_id": user_id,
        "session_count": len(sessions),
        "trend": trend,
        "dimension_averages": averages,
    }

    logger.info(
        "get_progress_trend",
        user_id=user_id,
        sessions=len(sessions),
        trend=trend,
    )
    return [TextContent(type="text", text=json.dumps(response))]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _overall_avg(sessions: list[dict]) -> float:
    """Compute average overall score across sessions."""
    totals = []
    for s in sessions:
        scores = s.get("scores", {})
        overall = scores.get("overall")
        if isinstance(overall, (int, float)):
            totals.append(overall)
    return sum(totals) / len(totals) if totals else 0.0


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
    """Run the transcript-store MCP server via stdio transport."""
    logger.info("transcript_store_server_starting")

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
