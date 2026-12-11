"""Run the synthetic building-chat scenarios and capture responses for review."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import ai_assistant
import app as app_module
from app import app
from ai_assistant import MODEL_NAME
from rag_index import CORPUS_PATH, INDEX_BATCH_SIZE, INDEX_DIR
from rag_retrieval import MAX_COSINE_DISTANCE

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_PATH = ROOT / "evaluation" / "scenarios.json"
DEMO_PREFIXES = {
    "buildings.json": "BLD-DEMO-",
    "zones.json": "ZON-DEMO-",
    "defects.json": "DEF-DEMO-",
    "interventions.json": "INT-DEMO-",
}


def synthetic_records(filename, reader):
    if filename not in DEMO_PREFIXES:
        raise ValueError(f"Scenario tools cannot access {filename}.")
    prefix = DEMO_PREFIXES[filename]
    return [
        record for record in reader(filename)
        if isinstance(record.get("id"), str) and record["id"].startswith(prefix)
    ]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_files():
    return {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in sorted(INDEX_DIR.rglob("*"))
        if path.is_file()
    }


def run():
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    results = []
    read_records = ai_assistant.read_json
    read_data = app_module.read_data
    retrieve = ai_assistant.retrieve_for_building

    def scenario_data(kind):
        if kind == "buildings":
            return synthetic_records("buildings.json", read_records)
        return read_data(kind)

    with patch.object(
        ai_assistant, "read_json",
        side_effect=lambda filename: synthetic_records(filename, read_records),
    ), patch.object(app_module, "read_data", side_effect=scenario_data), patch.object(
        ai_assistant, "retrieve_for_building",
        side_effect=lambda *args, **kwargs: retrieve(*args, **{
            **kwargs, "include_application_records": False
        }),
    ), patch.object(ai_assistant, "write_json", side_effect=RuntimeError(
        "Scenario runs must not write application records."
    )), patch.object(app_module, "write_data", side_effect=RuntimeError(
        "Scenario runs must not write application records."
    )):
        for scenario in scenarios["scenarios"]:
            client = app.test_client()
            transcript = []
            for question in scenario["turns"]:
                started = time.perf_counter()
                response = client.post(
                    "/api/chat",
                    json={"building_id": scenario["building_id"], "message": question},
                )
                elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
                body = response.get_json()
                if not isinstance(body, dict):
                    raise RuntimeError(f"Scenario {scenario['id']} returned non-JSON data.")
                transcript.append(
                    {
                        "input": question,
                        "http_status": response.status_code,
                        "response": body,
                        "latency_ms": elapsed_ms,
                    }
                )
            results.append(
                {
                    "id": scenario["id"],
                    "building_id": scenario["building_id"],
                    "expected_behavior": scenario["expected_behavior"],
                    "pass_criteria": scenario["pass_criteria"],
                    "transcript": transcript,
                    "review": "not_reviewed",
                }
            )
            print(f"Captured {scenario['id']}", flush=True)

    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "generation_model": MODEL_NAME,
            "generation_framework": f"google-genai {version('google-genai')}",
            "embedding_model": "all-MiniLM-L6-v2",
            "chromadb": version("chromadb"),
            "index_batch_size": INDEX_BATCH_SIZE,
            "tool_data_scope": "Records with demo fixture IDs only",
            "max_cosine_distance": MAX_COSINE_DISTANCE,
            "scenario_sha256": sha256_file(SCENARIOS_PATH),
            "corpus_sha256": sha256_file(CORPUS_PATH),
            "index_files_sha256": index_files(),
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path for captured JSON results")
    args = parser.parse_args()
    result = run()
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(result, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(f"Captured {len(result['results'])} scenarios in {args.output}")


if __name__ == "__main__":
    main()
