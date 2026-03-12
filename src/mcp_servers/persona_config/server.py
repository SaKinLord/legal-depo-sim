"""persona-config MCP server — witness persona management.

Exposes three tools for the LangGraph agents:
  - load_persona: retrieve a witness persona definition
  - update_state: update a persona's emotional/behavioral state mid-session
  - get_knowledge_boundary: query what the witness knows and doesn't know

Personas are stored in-memory as a static dataset of three built-in
witness profiles (hostile CFO, cooperative engineer, evasive executive).
Phase 4+ will load from YAML files on disk.
"""

from __future__ import annotations

import asyncio
import copy
import json

import structlog
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

logger = structlog.get_logger()

app = Server("persona-config")


# ------------------------------------------------------------------
# Built-in persona definitions
# ------------------------------------------------------------------


PERSONAS: dict[str, dict] = {
    "hostile_cfo": {
        "persona_id": "hostile_cfo",
        "name": "Robert Harrington",
        "title": "Chief Financial Officer",
        "company": "Meridian Technologies Inc.",
        "demeanor": "hostile",
        "cooperativeness": 0.3,
        "verbosity": 0.4,
        "evasion_triggers": [
            "financial irregularities",
            "offshore accounts",
            "board approval",
        ],
        "knowledge_boundary": {
            "knows_about": [
                "Q3 2024 financial statements",
                "Board meeting minutes 2023-2024",
                "Email thread with external auditors",
            ],
            "does_not_know": [
                "Engineering team operations",
                "HR complaints",
                "Sales pipeline details",
            ],
            "will_not_answer": [
                "Anything about personal finances",
                "Communications with personal attorney",
            ],
        },
        "system_prompt_hint": (
            "You are Robert Harrington, CFO of Meridian Technologies. "
            "You are hostile and uncooperative. Give short, clipped "
            "answers. Avoid volunteering information."
        ),
    },
    "cooperative_engineer": {
        "persona_id": "cooperative_engineer",
        "name": "Sarah Chen",
        "title": "Senior Software Engineer",
        "company": "Meridian Technologies Inc.",
        "demeanor": "cooperative",
        "cooperativeness": 0.8,
        "verbosity": 0.7,
        "evasion_triggers": [
            "proprietary algorithms",
            "trade secrets",
        ],
        "knowledge_boundary": {
            "knows_about": [
                "Software architecture and deployment logs",
                "QA test results for Q3 2024",
                "Internal Slack conversations about system outage",
            ],
            "does_not_know": [
                "Financial statements",
                "Board decisions",
                "Executive compensation",
            ],
            "will_not_answer": [
                "Source code specifics covered by NDA",
            ],
        },
        "system_prompt_hint": (
            "You are Sarah Chen, a senior engineer at Meridian Technologies. "
            "You are cooperative and try to be helpful, but you won't "
            "reveal proprietary technical details."
        ),
    },
    "evasive_executive": {
        "persona_id": "evasive_executive",
        "name": "James Thornton",
        "title": "Vice President of Operations",
        "company": "Meridian Technologies Inc.",
        "demeanor": "evasive",
        "cooperativeness": 0.5,
        "verbosity": 0.6,
        "evasion_triggers": [
            "supply chain delays",
            "quality control failures",
            "vendor kickbacks",
        ],
        "knowledge_boundary": {
            "knows_about": [
                "Supply chain logistics and vendor contracts",
                "Warehouse operations Q1-Q4 2024",
                "Internal memo on quality control issues",
            ],
            "does_not_know": [
                "Software systems",
                "Financial audit details",
                "Legal strategy",
            ],
            "will_not_answer": [
                "Details about vendor selection process",
                "Personal relationships with vendors",
            ],
        },
        "system_prompt_hint": (
            "You are James Thornton, VP of Operations at Meridian Technologies. "
            "You are evasive — give technically truthful answers that avoid "
            "the real substance of questions. Say 'I don't recall' often."
        ),
    },
}

# Runtime state overrides keyed by "session_id:persona_id" to isolate
# concurrent sessions using the same persona.
_persona_states: dict[str, dict] = {}


# ------------------------------------------------------------------
# Tool definitions
# ------------------------------------------------------------------


@app.list_tools()
async def list_tools() -> list[Tool]:
    """Register available tools with their JSON Schema inputs."""
    return [
        Tool(
            name="load_persona",
            description=(
                "Load a witness persona definition by ID. Returns name, "
                "title, demeanor, knowledge boundaries, and system prompt hint."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "persona_id": {
                        "type": "string",
                        "description": (
                            "Persona identifier: hostile_cfo, "
                            "cooperative_engineer, evasive_executive"
                        ),
                    },
                },
                "required": ["persona_id"],
            },
        ),
        Tool(
            name="update_state",
            description=(
                "Update a persona's runtime state (e.g. emotional "
                "escalation, cooperativeness shift mid-session)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "persona_id": {
                        "type": "string",
                        "description": "Persona identifier",
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Session ID to scope state isolation",
                    },
                    "updates": {
                        "type": "object",
                        "description": (
                            'Key-value pairs to update (e.g. {"cooperativeness": 0.1})'
                        ),
                    },
                },
                "required": ["persona_id", "updates"],
            },
        ),
        Tool(
            name="get_knowledge_boundary",
            description=(
                "Get what the witness knows, doesn't know, and will "
                "refuse to answer. Used to ground witness responses."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "persona_id": {
                        "type": "string",
                        "description": "Persona identifier",
                    },
                },
                "required": ["persona_id"],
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
        "load_persona": _handle_load_persona,
        "update_state": _handle_update_state,
        "get_knowledge_boundary": _handle_knowledge_boundary,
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


def _state_key(session_id: str | None, persona_id: str) -> str:
    """Build a session-scoped key for persona state isolation."""
    return f"{session_id or '_default'}:{persona_id}"


def clear_session_state(session_id: str) -> int:
    """Remove all runtime persona state for a finished session.

    Returns the number of keys removed.
    """
    prefix = f"{session_id}:"
    to_remove = [k for k in _persona_states if k.startswith(prefix)]
    for k in to_remove:
        del _persona_states[k]
    if to_remove:
        logger.info("session_state_cleared", session_id=session_id, keys=len(to_remove))
    return len(to_remove)


def _get_persona(persona_id: str, session_id: str | None = None) -> dict | None:
    """Get persona with any runtime state overrides applied."""
    base = PERSONAS.get(persona_id)
    if base is None:
        return None
    result = copy.deepcopy(base)
    overrides = _persona_states.get(_state_key(session_id, persona_id), {})
    result.update(overrides)
    return result


async def _handle_load_persona(args: dict) -> list[TextContent]:
    """Load a full persona definition."""
    persona_id = args["persona_id"]
    session_id = args.get("session_id")
    persona = _get_persona(persona_id, session_id=session_id)

    if persona is None:
        return [
            _error(
                f"Persona not found: {persona_id}. Available: "
                f"{', '.join(sorted(PERSONAS.keys()))}",
                "NOT_FOUND",
            )
        ]

    logger.info("load_persona", persona_id=persona_id)
    return [TextContent(type="text", text=json.dumps(persona))]


async def _handle_update_state(args: dict) -> list[TextContent]:
    """Apply runtime state updates to a persona."""
    persona_id = args["persona_id"]
    session_id = args.get("session_id")
    updates = args["updates"]

    if persona_id not in PERSONAS:
        return [
            _error(
                f"Persona not found: {persona_id}",
                "NOT_FOUND",
            )
        ]

    key = _state_key(session_id, persona_id)
    if key not in _persona_states:
        _persona_states[key] = {}
    _persona_states[key].update(updates)

    logger.info("update_state", persona_id=persona_id, updates=list(updates.keys()))
    return [
        TextContent(
            type="text",
            text=json.dumps(
                {
                    "persona_id": persona_id,
                    "updated_fields": list(updates.keys()),
                    "status": "ok",
                }
            ),
        )
    ]


async def _handle_knowledge_boundary(args: dict) -> list[TextContent]:
    """Return knowledge boundary for a persona."""
    persona_id = args["persona_id"]
    session_id = args.get("session_id")
    persona = _get_persona(persona_id, session_id=session_id)

    if persona is None:
        return [
            _error(
                f"Persona not found: {persona_id}",
                "NOT_FOUND",
            )
        ]

    boundary = persona.get("knowledge_boundary", {})
    response = {
        "persona_id": persona_id,
        "name": persona.get("name", ""),
        **boundary,
    }

    logger.info("get_knowledge_boundary", persona_id=persona_id)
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
    """Run the persona-config MCP server via stdio transport."""
    logger.info("persona_config_server_starting")

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
