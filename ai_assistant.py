import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from flask import session
from google import genai
from google.genai import types

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SYSTEM_INSTRUCTION = """
You are a conversational assistant for a heritage-building survey application.
Use tools to retrieve actual buildings, zones, defects and approved interventions.
Never invent records. Ask follow-up questions if information is missing or ambiguous.
Do not make definitive structural-safety judgements or silently infer severity/priority.
For a new defect, call prepare_defect_record only when all fields are known.
That tool stages a draft but DOES NOT save it. Show the draft and ask the user to
reply YES to save or NO to discard. Never claim a record was saved before confirmation.
Only describe interventions returned by the approved catalogue.
RESPONSE FORMATTING RULES:

1. When listing registered buildings, use a concise bullet list.
2. When listing zones, use a concise bullet list.
3. When listing defects, ALWAYS use a Markdown table.
4. The defect table should contain these columns:
   - Defect ID
   - Zone
   - Defect Type
   - Severity
   - Priority
5. Do not include lengthy descriptions in the defect table.
6. After the table, mention the total number of defects.
7. Offer to provide detailed information about a specific defect
   if the user wants it.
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

def get_buildings() -> str:
    """List registered buildings and their IDs and locations."""
    return json.dumps([
        {"id": b.get("id"), "name": b.get("name"), "location": b.get("location")}
        for b in read_json("buildings.json")
    ], ensure_ascii=False)

def get_zones(building_name: str) -> str:
    """List zones registered under a building. Use the exact building name."""
    buildings = [b for b in read_json("buildings.json")
                 if b.get("name", "").casefold() == building_name.casefold()]
    if len(buildings) != 1:
        return json.dumps({"error": "Building not found or ambiguous. Ask the user to select a registered building."})
    zones = [z for z in read_json("zones.json") if z.get("building_id") == buildings[0]["id"]]
    return json.dumps(zones, ensure_ascii=False)

def get_defects(building_name: str) -> str:
    """Retrieve defects recorded against a building, including zone, severity, priority and status."""
    buildings = [b for b in read_json("buildings.json")
                 if b.get("name", "").casefold() == building_name.casefold()]
    if len(buildings) != 1:
        return json.dumps({"error": "Building not found or ambiguous."})
    zones = [z for z in read_json("zones.json") if z.get("building_id") == buildings[0]["id"]]
    zone_names = {z["id"]: z.get("name") for z in zones}
    defects = [d for d in read_json("defects.json") if d.get("zone_id") in zone_names]
    return json.dumps([
        {"id": d.get("id"), "title": d.get("title"), "zone": zone_names.get(d.get("zone_id")),
         "type": d.get("defect_type"), "severity": d.get("severity"),
         "priority": d.get("priority"), "status": d.get("status"),
         "description": d.get("description")} for d in defects
    ], ensure_ascii=False)

def get_approved_interventions(defect_type: str) -> str:
    """Find approved catalogue interventions applicable to a defect type."""
    rows = read_json("interventions.json")
    matches = [x for x in rows
               if defect_type.casefold() in x.get("suitable_for", "").casefold()
               or x.get("suitable_for", "").casefold() in defect_type.casefold()]
    return json.dumps(matches, ensure_ascii=False)

def prepare_defect_record(building_name: str, zone_name: str, title: str,
                          defect_type: str, description: str,
                          severity: str, priority: str) -> str:
    """Prepare (but do not save) a defect draft. The inspector must explicitly confirm it."""
    buildings = [b for b in read_json("buildings.json")
                 if b.get("name", "").casefold() == building_name.casefold()]
    if len(buildings) != 1:
        return json.dumps({"error": "Building not found or ambiguous. Ask the user to select a registered building."})
    zones = [z for z in read_json("zones.json")
             if z.get("building_id") == buildings[0]["id"]
             and z.get("name", "").casefold() == zone_name.casefold()]
    if len(zones) != 1:
        return json.dumps({"error": "Zone not found in this building or ambiguous. Retrieve zones and ask the user."})
    if severity not in {"Low", "Moderate", "High", "Critical"}:
        return json.dumps({"error": "Severity must be Low, Moderate, High or Critical."})
    if priority not in {"Low", "Medium", "High", "Urgent"}:
        return json.dumps({"error": "Priority must be Low, Medium, High or Urgent."})
    draft = {
        "building_id": buildings[0]["id"], "building_name": buildings[0]["name"],
        "zone_id": zones[0]["id"], "zone_name": zones[0]["name"],
        "title": title, "defect_type": defect_type, "description": description,
        "severity": severity, "priority": priority
    }
    session["pending_defect"] = draft
    return json.dumps({"status": "awaiting_confirmation", "draft": draft,
                       "instruction": "Show the draft and ask the user to reply YES to save or NO to discard."})

TOOLS = [get_buildings, get_zones, get_defects, get_approved_interventions, prepare_defect_record]

def ask_gemini(history):
    transcript = []
    for item in history[-12:]:
        role = "Inspector" if item["role"] == "user" else "Assistant"
        transcript.append(f"{role}: {item['text']}")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents="\\n".join(transcript) + "\\nAssistant:",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=TOOLS,
            temperature=0.2,
            max_output_tokens=700
        )
    )
    return response.text or "I couldn't generate a response. Please try again."

def commit_pending_defect():
    draft = session.get("pending_defect")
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
    session.pop("pending_defect", None)
    return record

def discard_pending_defect():
    session.pop("pending_defect", None)
