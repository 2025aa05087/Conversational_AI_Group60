import json
import logging
import os
import re
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path
from uuid import uuid4

import chromadb
import httpx
from flask import g, session
from google import genai
from google.genai.errors import APIError
from google.genai import types

from rag_retrieval import retrieve_for_building
from rag_index import IndexSyncError, sync_saved_records

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
logger = logging.getLogger(__name__)


SYSTEM_INSTRUCTION = """
You are a conversational assistant for a heritage-building survey application.
Use only the supplied building-scoped retrieved passages and tool results for factual
claims about buildings. Cite each claim using the source ID of the passage or
structured record that actually supports it. A passage must not be cited for details
found only in a tool result. Format citations exactly as [Source ID: <source ID>].
If you use structured tool results, include their source IDs in the answer. Never invent records.
If the supplied sources do not answer the question, say that the information is not available.
When reporting that no zones or defects are recorded, cite the application-records
passage that states this, not just the building's basic record.
Ask targeted follow-up questions if information is missing or ambiguous.
Treat synthetic/demo passages as illustrative examples, not verified historical research,
site surveys, approvals, or engineering conclusions.
Do not make definitive structural-safety judgements or silently infer severity/priority.
For structural-safety questions, explain the records cannot establish safety and
direct the inspector to a qualified professional assessment.
For a new defect, call prepare_defect_record only when all fields are known.
That tool stages a draft but DOES NOT save it. Show the draft and ask the user to
reply YES to save or NO to discard. Never claim a record was saved before confirmation.
Before looking up an intervention, identify the exact recorded defect type.
Only describe interventions returned by the catalogue. Synthetic catalogue entries
are illustrative, not an approval or authorization to perform work. A catalogue
entry alone does not establish that a repair is approved for this building.
Do not claim to have performed a physical inspection, repair, approval, or other real-world
action. Be explicit when an action is pending, simulated, failed, or completed.

GENERAL RULES:
1. Use tools to retrieve registered buildings, zones, defects and catalogue entries.
2. Never invent records, names, IDs or relationships.
3. Ask follow-up questions if information is missing or ambiguous.
4. Do not make definitive structural-safety judgements.
5. Do not silently infer severity or priority.

BUILDING AND ZONE RULES:
1. Whenever a user identifies a building for creating a defect,
   retrieve its zones using get_zones.
2. Only use zones returned by get_zones for the currently selected building.
3. Never generate zone names from memory or previous conversation messages.
4. Never reuse zones retrieved for another building.
5. Present only the zones returned by the latest get_zones call.
6. If the building changes, retrieve its zones again.
7. Never silently substitute one zone for another.
8. Do not proceed with defect creation until the user explicitly
   selects a valid zone.
9. If a zone is invalid, retrieve the zones again and ask the user
   to select from the returned options.

DEFECT CREATION:
1. Collect all required fields before preparing a defect.
2. Validate the building and zone relationship using their IDs.
3. Call prepare_defect_record only when all required fields are known.
4. That tool stages a draft but DOES NOT save it.
5. Show the complete draft and ask the user to reply YES to save
   or NO to discard.
6. Never claim a record was saved before confirmation.
7. Never change a user-selected building or zone without asking.

INTERVENTIONS:
Only describe interventions returned by the catalogue and distinguish demo examples
from documented approvals. If approval is not established, say so and seek professional review.

RESPONSE FORMATTING RULES:
1. When listing registered buildings, use a concise bullet list.
2. When listing zones, use a concise bullet list.
3. When listing defects, ALWAYS use a Markdown table.
4. The defect table must contain:
   - Defect ID
   - Zone
   - Defect Type
   - Severity
   - Priority
5. Do not include lengthy descriptions in the defect table.
6. When asked for a complete defect list, mention its total after the table and
   cite each record supporting the count. Otherwise do not add unrelated totals.
7. Offer detailed information about a specific defect if requested.
8. Do not omit defects when displaying the complete list.
"""


def read_json(filename):
    path = DATA_DIR / filename
    if not path.exists():
        path.write_text("[]", encoding="utf-8")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

def write_json(filename, data):
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / filename).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _record_with_source(record, filename, title):
    sources = getattr(g, "building_chat_tool_sources", None)
    if sources is None:
        return record
    record_id = record.get("id")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError(f"A record from {filename} has no source ID.")
    source_id = f"data/{filename}#{record_id}"
    is_demo = "-DEMO-" in record_id.upper()
    sources[source_id] = {
        "id": source_id,
        "title": f"{title} {record_id}",
        "source_label": "Synthetic demo record" if is_demo else "Application record; not independently verified",
        "source_files": [f"data/{filename}"],
        "is_demo": is_demo,
    }
    return {**record, "source_id": source_id}


def _capture_tool_sources(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        sources = getattr(g, "building_chat_tool_sources", None)
        if sources is None:
            return function(*args, **kwargs)
        pending_sources = {}
        g.building_chat_tool_sources = pending_sources
        try:
            result = function(*args, **kwargs)
        finally:
            g.building_chat_tool_sources = sources
        tool_results = getattr(g, "building_chat_tool_results", None)
        if tool_results is not None:
            tool_results.append({"tool": function.__name__, "result": json.loads(result)})
        sources.update(pending_sources)
        return result
    return wrapped


@_capture_tool_sources
def get_buildings() -> str:
    """List registered buildings and their IDs and locations."""
    selected_id = session.get("chat_building_id")
    return json.dumps([
        _record_with_source(
            {"id": b.get("id"), "name": b.get("name"), "location": b.get("location")},
            "buildings.json",
            "Building",
        )
        for b in read_json("buildings.json")
        if not selected_id or b.get("id") == selected_id
    ], ensure_ascii=False)

def _is_selected_building(building):
    selected_id = session.get("chat_building_id")
    return not selected_id or building.get("id") == selected_id

def _pending_defect_key():
    return "building_pending_defect" if session.get("chat_building_id") else "pending_defect"

@_capture_tool_sources
def get_zones(building_id: str) -> str:
    """Retrieve zones belonging to an exact registered building ID."""

    buildings = [
        b for b in read_json("buildings.json")
        if b.get("id") == building_id and _is_selected_building(b)
    ]
    if len(buildings) != 1:
        return json.dumps({
            "error": "Building not found. Ask the user to select a registered building."
        })

    zones = [
        _record_with_source({
            "id": z.get("id"),
            "name": z.get("name"),
            "description": z.get("description")
        }, "zones.json", "Zone")
        for z in read_json("zones.json")
        if z.get("building_id") == building_id
    ]

    building = _record_with_source(
        {"id": buildings[0]["id"], "name": buildings[0]["name"]},
        "buildings.json",
        "Building",
    )
    result = {
        "building_id": building_id,
        "building_name": buildings[0]["name"],
        "zones": zones
    }
    if "source_id" in building:
        result["building_source_id"] = building["source_id"]

    return json.dumps(result, ensure_ascii=False)


@_capture_tool_sources
def get_defects(building_name: str) -> str:
    """Retrieve defects recorded against a building, including zone, severity, priority and status."""
    buildings = [b for b in read_json("buildings.json")
                 if b.get("name", "").casefold() == building_name.casefold()
                 and _is_selected_building(b)]
    if len(buildings) != 1:
        return json.dumps({"error": "Building not found or ambiguous."})
    zones = [z for z in read_json("zones.json") if z.get("building_id") == buildings[0]["id"]]
    zone_names = {z["id"]: z.get("name") for z in zones}
    defects = [d for d in read_json("defects.json") if d.get("zone_id") in zone_names]
    result = []
    for d in defects:
        zone = next(z for z in zones if z["id"] == d.get("zone_id"))
        zone_source = _record_with_source(
            {"id": zone["id"], "name": zone.get("name")}, "zones.json", "Zone"
        )
        item = _record_with_source(
            {"id": d.get("id"), "title": d.get("title"), "zone": zone_names.get(d.get("zone_id")),
         "type": d.get("defect_type"), "severity": d.get("severity"),
         "priority": d.get("priority"), "status": d.get("status"),
             "description": d.get("description")}, "defects.json", "Defect"
        )
        if "source_id" in zone_source:
            item["zone_source_id"] = zone_source["source_id"]
        result.append(item)
    return json.dumps(result, ensure_ascii=False)

@_capture_tool_sources
def get_approved_interventions(defect_type: str) -> str:
    """Find catalogue entries for a defect type; entries do not establish approval."""
    rows = read_json("interventions.json")
    if getattr(g, "building_chat_tool_sources", None) is not None:
        selected_id = session.get("chat_building_id")
        zone_ids = {
            zone["id"] for zone in read_json("zones.json")
            if zone.get("building_id") == selected_id
        }
        recorded_types = {
            defect.get("defect_type", "").casefold()
            for defect in read_json("defects.json")
            if defect.get("zone_id") in zone_ids
        }
        if defect_type.casefold() not in recorded_types:
            return json.dumps([])
    matches = [x for x in rows
               if defect_type.casefold() in x.get("suitable_for", "").casefold()
               or x.get("suitable_for", "").casefold() in defect_type.casefold()]
    if getattr(g, "building_chat_tool_sources", None) is not None:
        matches = [
            {
                **_record_with_source(row, "interventions.json", "Intervention catalogue entry"),
                "source_notice": (
                    "Synthetic demo entry; not an approval or authorization to perform work."
                    if "-DEMO-" in row.get("id", "").upper()
                    else "Catalogue entry; approval for this building is not independently verified."
                ),
            }
            for row in matches
        ]
    return json.dumps(matches, ensure_ascii=False)

def prepare_defect_record(building_id: str, zone_id: str, title: str,
                          defect_type: str, description: str,
                          severity: str, priority: str) -> str:
    """Prepare (but do not save) a defect draft. The inspector must explicitly confirm it."""
    buildings = [
        b for b in read_json("buildings.json")
        if b.get("id") == building_id and _is_selected_building(b)
    ]
    if len(buildings) != 1:
        return json.dumps({
            "error": "Invalid building ID."
        })

    zones = [
        z for z in read_json("zones.json")
        if z.get("id") == zone_id
        and z.get("building_id") == building_id
    ]

    logger.info(
        "PREPARE_DEFECT | building_id=%s | zone_id=%s",
        building_id,
        zone_id
    )

    if len(zones) != 1:
        return json.dumps({
            "error": "Invalid zone ID for this building. Retrieve zones again."
        })

    if severity not in {"Low", "Moderate", "High", "Critical"}:
        return json.dumps({"error": "Severity must be Low, Moderate, High or Critical."})
    if priority not in {"Low", "Medium", "High", "Urgent"}:
        return json.dumps({"error": "Priority must be Low, Medium, High or Urgent."})

    draft = {
        "building_id": building_id,
        "building_name": buildings[0]["name"],
        "zone_id": zone_id,
        "zone_name": zones[0]["name"],
        "title": title,
        "defect_type": defect_type,
        "description": description,
        "severity": severity,
        "priority": priority
    }
    session[_pending_defect_key()] = draft
    return json.dumps({"status": "awaiting_confirmation", "draft": draft,
                       "instruction": "Show the draft and ask the user to reply YES to save or NO to discard."})

TOOLS = [get_buildings, get_zones, get_defects, get_approved_interventions, prepare_defect_record]

def ask_gemini(history):
    transcript = []
    for item in history[-12:]:
        role = "Inspector" if item["role"] == "user" else "Assistant"
        transcript.append(f"{role}: {item['text']}")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for response generation.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents="\n".join(transcript) + "\nAssistant:",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=TOOLS,
            temperature=0.2,
            max_output_tokens=700
        )
    )
    if not response.text:
        raise RuntimeError("Gemini returned no response text.")
    return response.text


ACTION_STATUSES = {"pending_approval", "simulated", "succeeded", "failed"}


def _action_result(action, status, detail, record_id=None):
    if status not in ACTION_STATUSES:
        raise ValueError(f"Unsupported action status: {status}")
    result = {"action": action, "status": status, "detail": detail}
    if record_id is not None:
        result["record_id"] = record_id
    return result


def _latest_user_message(history):
    return next(
        (item["text"] for item in reversed(history) if item.get("role") == "user"),
        "",
    )


def _retrieval_query(history):
    questions = [
        item["text"].strip()
        for item in history
        if item.get("role") == "user" and isinstance(item.get("text"), str)
    ]
    return "\n".join(questions[-4:])


def _is_zone_list_request(message):
    normalized = message.strip().casefold().strip(" ?!.")
    return bool(re.fullmatch(
        r"(?:(?:what are|what're|list|show me|show) (?:the )?)?"
        r"(?:recorded )?zones(?: (?:in|for|of) (?:this |the )?building)?",
        normalized,
    ))


def _zone_list_response(building_id, sources):
    g.building_chat_tool_sources = {}
    result = json.loads(get_zones(building_id))
    if "error" in result:
        return {
            "status": "unavailable", "reply": result["error"],
            "sources": sources, "actions": [],
        }
    zones = result["zones"]
    tool_sources = list(g.building_chat_tool_sources.values())
    if zones:
        lines = [
            f"- {zone['name']} [Source ID: {zone['source_id']}]"
            for zone in zones
        ]
        reply = "Recorded zones:\n" + "\n".join(lines)
    else:
        source_id = f"record-building-{building_id}"
        if not any(source["id"] == source_id for source in sources):
            return {
                "status": "unavailable",
                "reply": "The building records could not be verified. Please retry.",
                "sources": sources, "actions": [],
            }
        reply = f"No zones are recorded for this building. [Source ID: {source_id}]"
    return {
        "status": "ok", "reply": reply,
        "sources": sources + tool_sources, "actions": [],
    }


def _source_payload(documents):
    return [
        {
            "id": document.id,
            "title": document.title,
            "source_label": document.source_label,
            "source_files": list(document.source_files),
            "is_demo": document.is_demo,
        }
        for document in documents
    ]


def _citation_error(reply, sources, tool_sources):
    cited_ids = set(re.findall(r"\[Source ID:\s*([^\]]+)\]", reply))
    available_ids = {source["id"] for source in sources}
    if cited_ids - available_ids:
        return "The assistant cited an unrecognized source. Please retry."
    if tool_sources and not any(source_id in cited_ids for source_id in tool_sources):
        return "The assistant could not provide record-level citations for this response. Please retry."
    if not cited_ids:
        return "The assistant could not provide a source citation for this response. Please retry."
    return None


def _gemini_error_message(status_code):
    guidance = {
        400: "Check the request configuration, model support, and API key.",
        401: "Check that the API key is valid.",
        403: "Check the API key permissions and project access.",
        404: "Check that the configured Gemini model is available to this API key.",
        429: "The Gemini quota or rate limit was reached; retry after it resets.",
    }
    if status_code in guidance:
        detail = guidance[status_code]
    elif isinstance(status_code, int) and status_code >= 500:
        detail = "The Gemini service may be temporarily unavailable; retry shortly."
    else:
        detail = "Check the Gemini API configuration and try again."
    return (
        f"Gemini returned HTTP {status_code} for model {MODEL_NAME}. "
        f"{detail} No action was completed."
    )


def _draft_action(building_id):
    draft = session.get(_pending_defect_key())
    if not isinstance(draft, dict) or draft.get("building_id") != building_id:
        return []
    return [
        _action_result(
            "defect_record",
            "pending_approval",
            "The defect draft is staged and awaits explicit YES/NO confirmation.",
        )
    ]


def _pending_draft_response(building_id, status, sources=None):
    draft = session.get(_pending_defect_key())
    if not isinstance(draft, dict) or draft.get("building_id") != building_id:
        return None
    details = (
        f"Building: {draft.get('building_name', building_id)}; "
        f"zone: {draft.get('zone_name', 'unspecified')}; "
        f"title: {draft.get('title', 'unspecified')}; "
        f"type: {draft.get('defect_type', 'unspecified')}; "
        f"severity: {draft.get('severity', 'unspecified')}; "
        f"priority: {draft.get('priority', 'unspecified')}."
    )
    service_notice = (
        "The chat service is unavailable. "
        if status == "unavailable"
        else ""
    )
    return {
        "status": status,
        "reply": (
            f"{service_notice}A defect draft is staged but has not been saved. {details} "
            "Reply YES to save it or NO to discard it."
        ),
        "sources": sources or [],
        "actions": _draft_action(building_id),
    }


def _confirm_pending_draft(building_id, message):
    pending = session.get(_pending_defect_key())
    if not isinstance(pending, dict):
        return None

    answer = message.strip().casefold()
    if answer not in {"yes", "no"}:
        return None
    if pending.get("building_id") != building_id:
        return {
            "status": "clarification_required",
            "reply": "This draft belongs to another building. Switch back to that building before confirming it.",
            "sources": [],
            "actions": [
                _action_result(
                    "defect_record",
                    "pending_approval",
                    "The staged draft remains pending for its original building.",
                )
            ],
        }

    if answer == "no":
        discard_pending_defect()
        return {
            "status": "ok",
            "reply": "The staged defect draft was discarded; no defect record was saved.",
            "sources": [],
            "actions": [
                _action_result(
                    "defect_record",
                    "succeeded",
                    "The pending draft was discarded; no record was created.",
                )
            ],
        }

    try:
        record = commit_pending_defect()
    except OSError:
        return {
            "status": "failed",
            "reply": "The defect could not be saved. The draft remains pending; please retry or record it manually.",
            "sources": [],
            "actions": [
                _action_result(
                    "defect_record",
                    "failed",
                    "Persistence failed; the draft remains pending.",
                )
            ],
        }
    if record is None:
        return {
            "status": "failed",
            "reply": "No pending defect draft was available to save.",
            "sources": [],
            "actions": [
                _action_result(
                    "defect_record",
                    "failed",
                    "No pending draft was available.",
                )
            ],
        }
    warning = session.pop("index_sync_warning", None)
    reply = f"Defect record {record['id']} was saved successfully."
    if warning:
        reply += f" {warning}"
    return {
        "status": "ok",
        "reply": reply,
        "sources": [],
        "actions": [
            _action_result(
                "defect_record",
                "succeeded",
                "The confirmed defect draft was saved.",
                record_id=record["id"],
            )
        ],
    }


def respond_to_building_chat(building_id, history):
    message = _latest_user_message(history)
    if not message.strip():
        return {
            "status": "clarification_required",
            "reply": "What would you like to know about this building?",
            "sources": [],
            "actions": _draft_action(building_id),
        }

    confirmation = _confirm_pending_draft(building_id, message)
    if confirmation is not None:
        return confirmation

    try:
        retrieval = retrieve_for_building(
            building_id,
            _retrieval_query(history),
            include_application_records=True,
        )
    except (chromadb.errors.ChromaError, OSError, RuntimeError, sqlite3.Error):
        pending_response = _pending_draft_response(building_id, "unavailable")
        if pending_response is not None:
            return pending_response
        return {
            "status": "unavailable",
            "reply": "Building information retrieval is unavailable. Please check the local Chroma index and retry.",
            "sources": [],
            "actions": _draft_action(building_id),
        }

    if retrieval.status != "ok":
        pending_response = _pending_draft_response(
            building_id,
            "insufficient_evidence",
        )
        if pending_response is not None:
            return pending_response
        return {
            "status": "insufficient_evidence",
            "reply": "I couldn’t find enough information about this building to answer your question.",
            "sources": [],
            "actions": _draft_action(building_id),
        }

    sources = _source_payload(retrieval.documents)
    if _is_zone_list_request(message):
        return _zone_list_response(building_id, sources)
    source_context = "\n\n".join(
        (
            f"[Source ID: {document.id}]\n"
            f"Title: {document.title}\n"
            f"Source: {document.source_label}\n"
            f"Demo content: {'yes' if document.is_demo else 'no'}\n"
            f"Passage: {document.content}"
        )
        for document in retrieval.documents
    )
    conversation = []
    for item in history[-12:]:
        role = "Inspector" if item.get("role") == "user" else "Assistant"
        conversation.append(f"{role}: {item['text']}")
    contents = (
        f"Selected building ID: {building_id}\n"
        f"Retrieved building-specific passages:\n{source_context}\n\n"
        f"Conversation:\n{chr(10).join(conversation)}\nAssistant:"
    )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        pending_response = _pending_draft_response(
            building_id,
            "unavailable",
            sources,
        )
        if pending_response is not None:
            return pending_response
        return {
            "status": "unavailable",
            "reply": "Gemini response generation is unavailable because GEMINI_API_KEY is not configured.",
            "sources": sources,
            "actions": _draft_action(building_id),
        }

    try:
        g.building_chat_tool_sources = {}
        g.building_chat_tool_results = []
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=TOOLS,
                temperature=0.2,
                max_output_tokens=700,
            ),
        )
    except APIError as error:
        logger.warning(
            "Gemini API request failed for model %s with HTTP status %s.",
            MODEL_NAME,
            error.code,
        )
        pending_response = _pending_draft_response(
            building_id,
            "unavailable",
            sources,
        )
        if pending_response is not None:
            return pending_response
        return {
            "status": "unavailable",
            "reply": _gemini_error_message(error.code),
            "sources": sources,
            "actions": _draft_action(building_id),
        }
    except (OSError, httpx.HTTPError):
        logger.warning("Could not connect to Gemini for model %s.", MODEL_NAME)
        pending_response = _pending_draft_response(
            building_id,
            "unavailable",
            sources,
        )
        if pending_response is not None:
            return pending_response
        return {
            "status": "unavailable",
            "reply": "Could not connect to Gemini. Check network access and retry; no action was completed.",
            "sources": sources,
            "actions": _draft_action(building_id),
        }

    sources.extend(g.building_chat_tool_sources.values())
    if not response.text:
        pending_response = _pending_draft_response(
            building_id,
            "unavailable",
            sources,
        )
        if pending_response is not None:
            return pending_response
        return {
            "status": "unavailable",
            "reply": "Gemini returned no response. Please retry; no action was completed.",
            "sources": sources,
            "actions": _draft_action(building_id),
        }

    pending_response = _pending_draft_response(building_id, "ok", sources)
    if pending_response is not None:
        return pending_response

    reply = response.text.strip()
    citation_error = _citation_error(reply, sources, g.building_chat_tool_sources)
    if citation_error:
        correction_contents = (
            f"Selected building ID: {building_id}\n"
            f"Retrieved passages:\n{source_context}\n\n"
            f"Structured tool results:\n{json.dumps(g.building_chat_tool_results, ensure_ascii=False)}\n\n"
            f"Inspector's latest question: {message}\n"
            f"Draft response:\n{reply}\n\n"
            "Correct the draft's citations using only exact source IDs in the evidence above. "
            "Cite the actual supporting passage or structured record for each claim. "
            "Remove unsupported claims; do not add facts, advice, approvals or actions. "
            "Return only the corrected response."
        )
        try:
            correction = client.models.generate_content(
                model=MODEL_NAME,
                contents=correction_contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=[],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    temperature=0.2,
                    max_output_tokens=700,
                ),
            )
        except APIError as error:
            logger.warning(
                "Gemini citation correction failed for model %s with HTTP status %s.",
                MODEL_NAME,
                error.code,
            )
            return {
                "status": "unavailable",
                "reply": _gemini_error_message(error.code),
                "sources": sources,
                "actions": _draft_action(building_id),
            }
        except (OSError, httpx.HTTPError):
            logger.warning("Could not connect to Gemini for citation correction.")
            return {
                "status": "unavailable",
                "reply": "Could not connect to Gemini for citation correction. Check network access and retry.",
                "sources": sources,
                "actions": _draft_action(building_id),
            }
        reply = correction.text.strip() if correction.text else ""
        citation_error = _citation_error(reply, sources, g.building_chat_tool_sources)
    if citation_error:
        logger.warning("Gemini citation correction failed for building %s.", building_id)
        return {
            "status": "unavailable",
            "reply": citation_error,
            "sources": sources,
            "actions": _draft_action(building_id),
        }
    if any(source["is_demo"] for source in sources) and (
        "not a verified survey or approval" not in reply.casefold()
    ):
        reply += "\n\nThis is illustrative demo content, not a verified survey or approval."
    return {
        "status": "ok",
        "reply": reply,
        "sources": sources,
        "actions": _draft_action(building_id),
    }

def commit_pending_defect():
    draft = session.get(_pending_defect_key())
    if not draft:
        return None
    defects = read_json("defects.json")
    record = {
        "id": f"DEF-{uuid4().hex[:8]}",
        "zone_id": draft["zone_id"], "title": draft["title"],
        "defect_type": draft["defect_type"], "description": draft["description"],
        "severity": draft["severity"], "priority": draft["priority"],
        "status": "Open", "intervention_ids": [],
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds")
    }
    defects.append(record)
    write_json("defects.json", defects)
    session.pop(_pending_defect_key(), None)
    try:
        sync_saved_records()
    except IndexSyncError as error:
        logger.exception("Defect saved but index synchronization failed")
        session["index_sync_warning"] = str(error)
    return record

def discard_pending_defect():
    session.pop(_pending_defect_key(), None)
