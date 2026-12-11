import os
from dotenv import load_dotenv
load_dotenv()

from flask import Flask, render_template, request, redirect, url_for, flash, abort, jsonify, session
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import json
import re

from ai_assistant import ask_gemini, commit_pending_defect, discard_pending_defect, respond_to_building_chat
from rag_index import IndexSyncError, sync_saved_records

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "local-development-only-change-me")
app.config.setdefault("CHAT_RESPONSE_HANDLER", respond_to_building_chat)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DATA_FILES = {
    "buildings": "buildings.json",
    "zones": "zones.json",
    "defects": "defects.json",
    "inspections": "inspections.json",
    "interventions": "interventions.json",
    "priority_history": "priority_history.json",
}

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def read_data(kind):
    path = DATA_DIR / DATA_FILES[kind]
    if not path.exists():
        path.write_text("[]", encoding="utf-8")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

def write_data(kind, items):
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / DATA_FILES[kind]).write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if kind in {"buildings", "zones", "defects"}:
        try:
            sync_saved_records()
        except IndexSyncError as error:
            app.logger.exception("Record saved but index synchronization failed")
            flash(str(error), "error")

def new_id(prefix):
    return f"{prefix}-{uuid4().hex[:8]}"

def find_item(kind, item_id):
    return next((x for x in read_data(kind) if x.get("id") == item_id), None)

def required(value, field):
    value = (value or "").strip()
    if not value:
        raise ValueError(f"{field} is required.")
    return value

@app.template_filter("pretty_date")
def pretty_date(value):
    if not value:
        return "—"
    try:
        return datetime.fromisoformat(value).strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        return value

@app.route("/")
def dashboard():
    buildings = read_data("buildings")
    zones = read_data("zones")
    defects = read_data("defects")
    inspections = read_data("inspections")
    high = sum(1 for d in defects if d.get("priority") == "High")
    urgent = sum(1 for d in defects if d.get("priority") == "Urgent")
    return render_template(
        "dashboard.html", buildings=buildings, zones=zones, defects=defects,
        inspections=inspections, high=high, urgent=urgent
    )

@app.route("/building-chat")
def building_chat_page():
    buildings = read_data("buildings")
    selected_building_id = request.args.get("building_id", "")
    if selected_building_id and not any(
        building.get("id") == selected_building_id for building in buildings
    ):
        abort(404)
    return render_template(
        "building_chat.html",
        buildings=buildings,
        selected_building_id=selected_building_id,
    )

@app.route("/buildings", methods=["GET", "POST"])
def buildings_page():
    if request.method == "POST":
        try:
            item = {
                "id": new_id("BLD"),
                "name": required(request.form.get("name"), "Building name"),
                "location": required(request.form.get("location"), "Location"),
                "description": (request.form.get("description") or "").strip(),
                "created_at": now(),
            }
            items = read_data("buildings")
            items.append(item)
            write_data("buildings", items)
            flash("Building registered successfully.", "success")
            return redirect(url_for("building_detail", building_id=item["id"]))
        except ValueError as e:
            flash(str(e), "error")
    return render_template("buildings.html", buildings=read_data("buildings"))

@app.route("/buildings/<building_id>")
def building_detail(building_id):
    building = find_item("buildings", building_id)
    if not building:
        abort(404)
    zones = [z for z in read_data("zones") if z.get("building_id") == building_id]
    zone_ids = {z["id"] for z in zones}
    defects = [d for d in read_data("defects") if d.get("zone_id") in zone_ids]
    inspections = [i for i in read_data("inspections") if i.get("building_id") == building_id]
    interventions = read_data("interventions")
    history = read_data("priority_history")
    return render_template(
        "building_detail.html", building=building, zones=zones, defects=defects,
        inspections=inspections, interventions=interventions, history=history
    )

@app.route("/api/chat", methods=["POST"])
def building_chat():
    payload = request.get_json()
    if not isinstance(payload, dict):
        return jsonify(status="error", error="A JSON request body is required."), 400

    buildings = read_data("buildings")
    building_id = payload.get("building_id")
    if not isinstance(building_id, str) or not building_id.strip():
        return jsonify(
            status="clarification_required",
            reply="Choose a registered building before starting a building chat.",
            buildings=[{"id": item.get("id"), "name": item.get("name")} for item in buildings],
        )

    matches = [item for item in buildings if item.get("id") == building_id]
    if not matches:
        return jsonify(status="error", error="The selected building was not found."), 404
    if len(matches) > 1:
        return jsonify(
            status="clarification_required",
            reply="The selected building ID is ambiguous. Please contact an administrator.",
        ), 409
    building = matches[0]

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify(
            status="clarification_required",
            reply=f"What would you like to know about {building.get('name', 'this building')}?",
        )

    mentioned_buildings = []
    for item in buildings:
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        names = [name.strip()]
        item_id = item.get("id")
        if isinstance(item_id, str) and item_id.startswith("BLD-DEMO-") and name.endswith(" (Demo)"):
            names.append(name[:-7].strip())
        if any(
            candidate and re.search(r"(?<!\w)" + re.escape(candidate) + r"(?!\w)", message, re.IGNORECASE)
            for candidate in names
        ):
            mentioned_buildings.append(item)
    mentioned_ids = {item.get("id") for item in mentioned_buildings}
    if len(mentioned_ids) > 1:
        choices = ", ".join(
            f"{item.get('name')} ({item.get('id')})" for item in mentioned_buildings
        )
        return jsonify(
            status="clarification_required",
            reply=f"Which building do you mean: {choices}?",
        )
    if mentioned_ids and building_id not in mentioned_ids:
        return jsonify(
            status="clarification_required",
            reply=(
                f"This chat is scoped to {building.get('name')}. "
                "Switch the selected building to ask about another one."
            ),
        )

    history = []
    if session.get("chat_building_id") == building_id:
        saved_history = session.get("building_chat_history", [])
        if isinstance(saved_history, list):
            history = saved_history
    transcript = history + [{"role": "user", "text": message.strip()}]
    session["chat_building_id"] = building_id
    response_handler = app.config.get("CHAT_RESPONSE_HANDLER")
    if not callable(response_handler):
        return jsonify(
            status="unavailable",
            error="The building chat response service is not configured.",
        ), 503

    response = response_handler(building_id, transcript)
    if not isinstance(response, dict) or not isinstance(response.get("reply"), str):
        raise RuntimeError("The chat response service returned an invalid response.")

    reply = response["reply"].strip()
    if not reply:
        raise RuntimeError("The chat response service returned an empty reply.")
    session["chat_building_id"] = building_id
    session["building_chat_history"] = (
        transcript + [{"role": "assistant", "text": reply}]
    )[-12:]
    return jsonify(
        status=response.get("status", "ok"),
        reply=reply,
        error=response.get("error"),
        sources=response.get("sources", []),
        actions=response.get("actions", []),
    )

@app.route("/buildings/<building_id>/zones", methods=["POST"])
def add_zone(building_id):
    if not find_item("buildings", building_id):
        abort(404)
    try:
        zone = {
            "id": new_id("ZON"), "building_id": building_id,
            "name": required(request.form.get("name"), "Zone name"),
            "description": (request.form.get("description") or "").strip(),
            "created_at": now(),
        }
        items = read_data("zones")
        items.append(zone)
        write_data("zones", items)
        flash("Zone added.", "success")
    except ValueError as e:
        flash(str(e), "error")
    return redirect(url_for("building_detail", building_id=building_id))

@app.route("/buildings/<building_id>/defects", methods=["POST"])
def add_defect(building_id):
    if not find_item("buildings", building_id):
        abort(404)
    zone = find_item("zones", request.form.get("zone_id", ""))
    if not zone or zone.get("building_id") != building_id:
        flash("Choose a valid zone for this building.", "error")
        return redirect(url_for("building_detail", building_id=building_id))
    try:
        defect = {
            "id": new_id("DEF"), "zone_id": zone["id"],
            "title": required(request.form.get("title"), "Defect title"),
            "defect_type": required(request.form.get("defect_type"), "Defect type"),
            "description": required(request.form.get("description"), "Observation"),
            "severity": request.form.get("severity", "Moderate"),
            "priority": request.form.get("priority", "Medium"),
            "status": "Open",
            "intervention_ids": [],
            "created_at": now(),
        }
        defects = read_data("defects")
        defects.append(defect)
        write_data("defects", defects)
        flash("Defect recorded.", "success")
    except ValueError as e:
        flash(str(e), "error")
    return redirect(url_for("building_detail", building_id=building_id))

@app.route("/buildings/<building_id>/inspections", methods=["POST"])
def add_inspection(building_id):
    if not find_item("buildings", building_id):
        abort(404)
    try:
        inspection = {
            "id": new_id("INSP"), "building_id": building_id,
            "date": request.form.get("date") or datetime.now().date().isoformat(),
            "inspector": required(request.form.get("inspector"), "Inspector name"),
            "observations": required(request.form.get("observations"), "Observations"),
            "created_at": now(),
        }
        items = read_data("inspections")
        items.append(inspection)
        write_data("inspections", items)
        flash("Inspection saved.", "success")
    except ValueError as e:
        flash(str(e), "error")
    return redirect(url_for("building_detail", building_id=building_id))

@app.route("/interventions", methods=["GET", "POST"])
def interventions_page():
    if request.method == "POST":
        try:
            intervention = {
                "id": new_id("INT"),
                "name": required(request.form.get("name"), "Intervention name"),
                "suitable_for": required(request.form.get("suitable_for"), "Applicable defect type"),
                "description": required(request.form.get("description"), "Intervention description"),
                "approval_reference": (request.form.get("approval_reference") or "").strip(),
                "created_at": now(),
            }
            items = read_data("interventions")
            items.append(intervention)
            write_data("interventions", items)
            flash("Intervention added to the approved-intervention catalogue.", "success")
        except ValueError as e:
            flash(str(e), "error")
    return render_template("interventions.html", interventions=read_data("interventions"))

@app.route("/defects/<defect_id>/map-intervention", methods=["POST"])
def map_intervention(defect_id):
    defect = find_item("defects", defect_id)
    intervention = find_item("interventions", request.form.get("intervention_id", ""))
    if not defect or not intervention:
        abort(404)
    if intervention["id"] not in defect.get("intervention_ids", []):
        defect.setdefault("intervention_ids", []).append(intervention["id"])
        defects = read_data("defects")
        defects = [defect if d["id"] == defect_id else d for d in defects]
        write_data("defects", defects)
    zone = find_item("zones", defect["zone_id"])
    flash("Intervention mapped to defect.", "success")
    return redirect(url_for("building_detail", building_id=zone["building_id"]))

@app.route("/defects/<defect_id>/priority", methods=["POST"])
def update_priority(defect_id):
    defect = find_item("defects", defect_id)
    if not defect:
        abort(404)
    new_priority = request.form.get("priority", "")
    reason = (request.form.get("reason") or "").strip()
    allowed = {"Low", "Medium", "High", "Urgent"}
    if new_priority not in allowed or not reason:
        flash("Select a valid priority and enter the reason for the change.", "error")
    elif new_priority != defect.get("priority"):
        history = read_data("priority_history")
        history.append({
            "id": new_id("HIST"), "defect_id": defect_id,
            "old_priority": defect.get("priority", "Medium"),
            "new_priority": new_priority, "reason": reason,
            "changed_by": (request.form.get("changed_by") or "Not specified").strip(),
            "changed_at": now(),
        })
        write_data("priority_history", history)
        defects = read_data("defects")
        for d in defects:
            if d["id"] == defect_id:
                d["priority"] = new_priority
        write_data("defects", defects)
        flash("Priority updated. Previous priority and rationale have been preserved.", "success")
    else:
        flash("The selected priority is already assigned; no change was made.", "info")
    zone = find_item("zones", defect["zone_id"])
    return redirect(url_for("building_detail", building_id=zone["building_id"]))

@app.route("/defects/<defect_id>/status", methods=["POST"])
def update_status(defect_id):
    defect = find_item("defects", defect_id)
    if not defect:
        abort(404)
    allowed = {"Open", "Under Review", "In Progress", "Completed"}
    status = request.form.get("status", "")
    if status in allowed:
        defects = read_data("defects")
        for d in defects:
            if d["id"] == defect_id:
                d["status"] = status
        write_data("defects", defects)
        flash("Defect status updated.", "success")
    zone = find_item("zones", defect["zone_id"])
    return redirect(url_for("building_detail", building_id=zone["building_id"]))

# adding code for AI-assistant
@app.route("/chat")
def chat_page():
    return render_template("chat.html")


@app.route("/chat/send", methods=["POST"])
def chat_api():
    session.pop("chat_building_id", None)
    message = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not message:
        return jsonify({"error": "Please enter a message."}), 400

    normalized = message.casefold().strip(" .!?")

    # Save a staged draft only after explicit confirmation.
    if session.get("pending_defect") and normalized in {
        "yes", "yes please", "confirm", "save", "save it", "confirm save"
    }:
        record = commit_pending_defect()
        reply = (
            f"Saved defect {record['id']}: {record['title']} "
            f"with {record['priority']} priority."
            if record else "I couldn't find a pending draft. Please describe it again."
        )
        warning = session.pop("index_sync_warning", None)
        if warning:
            reply += f" {warning}"
        history = session.get("chat_history", [])
        history.extend([{"role": "user", "text": message}, {"role": "assistant", "text": reply}])
        session["chat_history"] = history[-12:]
        return jsonify({"reply": reply})

    if session.get("pending_defect") and normalized in {
        "no", "no thanks", "cancel", "discard", "do not save", "don't save"
    }:
        discard_pending_defect()
        reply = "No problem. I discarded the draft; no defect record was created."
        history = session.get("chat_history", [])
        history.extend([{"role": "user", "text": message}, {"role": "assistant", "text": reply}])
        session["chat_history"] = history[-12:]
        return jsonify({"reply": reply})

    history = session.get("chat_history", [])
    history.append({"role": "user", "text": message})
    try:
        reply = ask_gemini(history)
    except Exception:
        app.logger.exception("Gemini request failed")
        return jsonify({
            "error": "Gemini could not complete the request. Check your API key, model name, quota and internet connection."
        }), 502

    history.append({"role": "assistant", "text": reply})
    session["chat_history"] = history[-12:]
    return jsonify({"reply": reply})

@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for kind in DATA_FILES:
        if not (DATA_DIR / DATA_FILES[kind]).exists():
            write_data(kind, [])
    app.run(debug=True)
