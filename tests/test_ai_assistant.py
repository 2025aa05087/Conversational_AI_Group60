import os
import json
import unittest
from unittest.mock import Mock, patch

from google.genai.errors import APIError

import ai_assistant
from rag_retrieval import RetrievedDocument, RetrievalResult


class BuildingChatResponseTests(unittest.TestCase):
    def setUp(self):
        from flask import Flask

        self.flask_app = Flask(__name__)
        self.flask_app.secret_key = "test-secret"
        self.document = RetrievedDocument(
            id="demo-bld-001-overview",
            title="Haveli demo overview",
            content="The synthetic summary mentions dampness near the courtyard drain.",
            source_label="Synthetic demo notes",
            source_files=("data/buildings.json",),
            is_demo=True,
            distance=0.68,
        )
        self.retrieval = RetrievalResult("ok", [self.document])

    def _respond(self, building_id, history):
        from flask import session

        with self.flask_app.test_request_context("/"):
            session["chat_building_id"] = building_id
            return ai_assistant.respond_to_building_chat(building_id, history)

    def _successful_client(self, text="The record notes dampness [Source ID: demo-bld-001-overview]."):
        client = Mock()
        client.models.generate_content.return_value.text = text
        return client

    def test_recorded_zones_are_listed_from_the_selected_building(self):
        records = {
            "buildings.json": [{"id": "BLD-DEMO-001", "name": "Demo"}],
            "zones.json": [
                {"id": "ZON-DEMO-001", "building_id": "BLD-DEMO-001", "name": "Courtyard"},
                {"id": "ZON-OTHER", "building_id": "BLD-OTHER", "name": "Other"},
            ],
        }
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant, "read_json", side_effect=lambda name: records[name]), \
                patch.object(ai_assistant.genai, "Client") as factory:
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What are the recorded zones?"}]
            )
        self.assertIn("Courtyard [Source ID: data/zones.json#ZON-DEMO-001]", response["reply"])
        self.assertNotIn("Other", response["reply"])
        factory.assert_not_called()

    def test_no_zones_uses_the_indexed_record_as_evidence(self):
        document = RetrievedDocument(
            id="record-building-BLD-DEMO-001", title="Building records",
            content="Recorded zones: None.", source_label="Application records",
            source_files=("data/zones.json",), is_demo=False, distance=None,
        )
        records = {
            "buildings.json": [{"id": "BLD-DEMO-001", "name": "Demo"}],
            "zones.json": [],
        }
        with patch.object(ai_assistant, "retrieve_for_building", return_value=RetrievalResult("ok", [document])), \
                patch.object(ai_assistant, "read_json", side_effect=lambda name: records[name]):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "recorded zones"}]
            )
        self.assertIn("No zones are recorded", response["reply"])
        self.assertIn("[Source ID: record-building-BLD-DEMO-001]", response["reply"])

    def test_passes_retrieved_context_and_returns_source_attribution(self):
        client = self._successful_client(
            "The synthetic demo notes describe dampness near the courtyard drain "
            "[Source ID: demo-bld-001-overview]."
        )
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client) as factory, \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001",
                [{"role": "user", "text": "What is near the drain?"}],
            )

        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["sources"][0]["id"], "demo-bld-001-overview")
        self.assertEqual(response["sources"][0]["source_label"], "Synthetic demo notes")
        self.assertIn("Source ID: demo-bld-001-overview", factory.return_value.models.generate_content.call_args.kwargs["contents"])
        self.assertIn("illustrative", response["reply"].casefold())
        self.assertIn("[Source ID: demo-bld-001-overview]", response["reply"])

    def test_invalid_tool_citation_is_retried_once_without_tools(self):
        client = Mock()

        def generate(**kwargs):
            if kwargs["config"].tools:
                ai_assistant.get_defects("Old City Merchant Haveli (Demo)")
                return Mock(text="High severity [Source ID: invented].")
            return Mock(text="High severity [Source ID: data/defects.json#DEF-DEMO-003].")

        client.models.generate_content.side_effect = generate
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What is the severity?"}]
            )

        self.assertEqual(response["status"], "ok")
        self.assertIn("[Source ID: data/defects.json#DEF-DEMO-003]", response["reply"])
        self.assertEqual(client.models.generate_content.call_count, 2)
        retry = client.models.generate_content.call_args.kwargs
        self.assertEqual(retry["config"].tools, [])
        self.assertTrue(retry["config"].automatic_function_calling.disable)
        self.assertIn('"source_id": "data/defects.json#DEF-DEMO-003"', retry["contents"])

    def test_retry_service_failure_is_reported_without_claiming_success(self):
        client = Mock()
        client.models.generate_content.side_effect = [
            Mock(text="An answer without citations."),
            APIError(503, {"message": "offline"}),
        ]
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What is recorded?"}]
            )

        self.assertEqual(response["status"], "unavailable")
        self.assertIn("HTTP 503", response["reply"])
        self.assertEqual(client.models.generate_content.call_count, 2)

    def test_returned_tool_records_have_individual_sources_without_other_buildings(self):
        tool_results = {}
        client = self._successful_client(
            "The recorded severity is High [Source ID: data/defects.json#DEF-DEMO-003]."
        )

        def generate(**kwargs):
            tool_results["defects"] = json.loads(ai_assistant.get_defects("Selected"))
            tool_results["other"] = json.loads(ai_assistant.get_defects("Other"))
            ai_assistant.get_defects("Selected")
            return Mock(text=client.models.generate_content.return_value.text)

        records = {
            "buildings.json": [
                {"id": "BLD-DEMO-001", "name": "Selected"},
                {"id": "BLD-DEMO-002", "name": "Other"},
            ],
            "zones.json": [
                {"id": "ZON-DEMO-002", "building_id": "BLD-DEMO-001", "name": "Courtyard"},
                {"id": "ZON-DEMO-004", "building_id": "BLD-DEMO-002", "name": "Hall"},
            ],
            "defects.json": [
                {"id": "DEF-DEMO-003", "zone_id": "ZON-DEMO-002", "severity": "High"},
                {"id": "DEF-DEMO-005", "zone_id": "ZON-DEMO-004", "severity": "Low"},
            ],
        }
        client.models.generate_content.side_effect = generate
        with patch.object(ai_assistant, "read_json", side_effect=lambda name: records[name]), \
                patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What is the severity?"}]
            )

        ids = [source["id"] for source in response["sources"]]
        self.assertIn("data/defects.json#DEF-DEMO-003", ids)
        self.assertIn("data/zones.json#ZON-DEMO-002", ids)
        self.assertNotIn("data/defects.json#DEF-DEMO-005", ids)
        self.assertEqual(ids.count("data/defects.json#DEF-DEMO-003"), 1)
        self.assertEqual(tool_results["defects"][0]["source_id"], "data/defects.json#DEF-DEMO-003")
        self.assertIn("error", tool_results["other"])
        self.assertIn("data/defects.json#DEF-DEMO-003", response["reply"])

    def test_demo_intervention_is_attributed_and_not_presented_as_approval(self):
        client = self._successful_client("The catalogue lists an example.")
        observed = {}

        def generate(**kwargs):
            observed["tool"] = json.loads(ai_assistant.get_approved_interventions("Wall crack"))
            observed["instruction"] = kwargs["config"].system_instruction
            return Mock(text="The catalogue lists an example [Source ID: data/interventions.json#INT-DEMO-001].")

        client.models.generate_content.side_effect = generate
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What repair is approved?"}]
            )

        source = next(s for s in response["sources"] if s["id"] == "data/interventions.json#INT-DEMO-001")
        self.assertTrue(source["is_demo"])
        self.assertEqual(observed["tool"][0]["source_id"], source["id"])
        self.assertIn("not an approval", observed["tool"][0]["source_notice"].casefold())
        self.assertIn("not an approval", observed["instruction"].casefold())
        self.assertIn("not a verified survey or approval", response["reply"].casefold())

    def test_failed_tool_call_does_not_capture_partial_sources(self):
        from flask import g, session

        with self.flask_app.test_request_context("/"):
            session["chat_building_id"] = "BLD-DEMO-001"
            g.building_chat_tool_sources = {}
            with patch.object(ai_assistant, "read_json", return_value=[
                {"id": "BLD-DEMO-001", "name": "First"},
                {"name": "Missing ID"},
            ]):
                # Exercise a failure after at least one source was staged.
                session.pop("chat_building_id")
                with self.assertRaises(ValueError):
                    ai_assistant.get_buildings()
            self.assertEqual(g.building_chat_tool_sources, {})

    def test_intervention_tool_rejects_type_not_recorded_for_selected_building(self):
        from flask import g, session

        records = {
            "interventions.json": [{"id": "INT-DEMO-1", "suitable_for": "Wall crack"}],
            "zones.json": [{"id": "ZON-1", "building_id": "BLD-DEMO-002"}],
            "defects.json": [{"id": "DEF-1", "zone_id": "ZON-1", "defect_type": "Wall crack"}],
        }
        with self.flask_app.test_request_context("/"):
            session["chat_building_id"] = "BLD-DEMO-001"
            g.building_chat_tool_sources = {}
            with patch.object(ai_assistant, "read_json", side_effect=lambda name: records[name]):
                result = json.loads(ai_assistant.get_approved_interventions("Wall crack"))
            self.assertEqual(result, [])
            self.assertEqual(g.building_chat_tool_sources, {})

    def test_tool_based_answer_without_record_citation_is_not_reported_as_grounded(self):
        client = self._successful_client()

        def generate(**kwargs):
            if kwargs["config"].tools:
                ai_assistant.get_defects("Old City Merchant Haveli (Demo)")
            return Mock(text="The recorded severity is High [Source ID: demo-bld-001-overview].")

        client.models.generate_content.side_effect = generate
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What is the severity?"}]
            )

        self.assertEqual(response["status"], "unavailable")
        self.assertIn("could not provide record-level citations", response["reply"])
        self.assertNotIn("severity is High", response["reply"])

    def test_unknown_citation_is_not_reported_as_grounded(self):
        client = self._successful_client(
            "The record notes dampness [Source ID: invented-document]."
        )
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What is near the drain?"}]
            )

        self.assertEqual(response["status"], "unavailable")
        self.assertIn("unrecognized source", response["reply"])

    def test_passage_based_answer_without_citation_is_not_reported_as_grounded(self):
        client = self._successful_client("The record notes dampness.")
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001", [{"role": "user", "text": "What is near the drain?"}]
            )

        self.assertEqual(response["status"], "unavailable")
        self.assertIn("could not provide a source citation", response["reply"])

    def test_insufficient_evidence_does_not_call_gemini(self):
        with patch.object(
            ai_assistant,
            "retrieve_for_building",
            return_value=RetrievalResult("insufficient_evidence", []),
        ), patch.object(ai_assistant.genai, "Client") as client_factory:
            response = self._respond(
                "BLD-DEMO-001",
                [{"role": "user", "text": "What is the capital of France?"}],
            )

        self.assertEqual(response["status"], "insufficient_evidence")
        self.assertEqual(response["sources"], [])
        client_factory.assert_not_called()

    def test_missing_generation_key_reports_unavailable(self):
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client") as client_factory, \
                patch.dict(os.environ, {}, clear=True):
            response = self._respond(
                "BLD-DEMO-001",
                [{"role": "user", "text": "What is recorded?"}],
            )

        self.assertEqual(response["status"], "unavailable")
        self.assertIn("GEMINI_API_KEY", response["reply"])
        client_factory.assert_not_called()

    def test_chroma_failure_reports_unavailable(self):
        with patch.object(
            ai_assistant,
            "retrieve_for_building",
            side_effect=RuntimeError("index missing"),
        ):
            response = self._respond(
                "BLD-DEMO-001",
                [{"role": "user", "text": "What is recorded?"}],
            )

        self.assertEqual(response["status"], "unavailable")
        self.assertIn("Chroma index", response["reply"])

    def test_generation_failure_does_not_claim_completion(self):
        client = Mock()
        client.models.generate_content.side_effect = APIError(503, {"message": "offline"})
        with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                patch.object(ai_assistant.genai, "Client", return_value=client), \
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            response = self._respond(
                "BLD-DEMO-001",
                [{"role": "user", "text": "What is recorded?"}],
            )

        self.assertEqual(response["status"], "unavailable")
        self.assertIn("HTTP 503", response["reply"])
        self.assertIn("no action was completed", response["reply"].casefold())

    def test_pending_defect_draft_is_not_reported_as_saved(self):
        from flask import session

        client = self._successful_client("Draft awaits confirmation.")
        with self.flask_app.test_request_context("/"):
            session["chat_building_id"] = "BLD-DEMO-001"
            session["building_pending_defect"] = {"building_id": "BLD-DEMO-001"}
            with patch.object(ai_assistant, "retrieve_for_building", return_value=self.retrieval), \
                    patch.object(ai_assistant.genai, "Client", return_value=client), \
                    patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
                response = ai_assistant.respond_to_building_chat(
                    "BLD-DEMO-001",
                    [{"role": "user", "text": "Tell me about this building."}],
                )

        self.assertEqual(response["actions"][0]["status"], "pending_approval")
        self.assertEqual(client.models.generate_content.call_count, 1)

    def test_confirmation_success_and_failure_are_reported_accurately(self):
        from flask import session

        for outcome, expected_status in [
            ({"id": "DEF-1"}, "succeeded"),
            (OSError("disk unavailable"), "failed"),
        ]:
            with self.flask_app.test_request_context("/"):
                session["chat_building_id"] = "BLD-DEMO-001"
                session["building_pending_defect"] = {"building_id": "BLD-DEMO-001"}
                if isinstance(outcome, Exception):
                    commit = patch.object(ai_assistant, "commit_pending_defect", side_effect=outcome)
                else:
                    commit = patch.object(ai_assistant, "commit_pending_defect", return_value=outcome)
                with commit:
                    response = ai_assistant.respond_to_building_chat(
                        "BLD-DEMO-001",
                        [{"role": "user", "text": "YES"}],
                    )

            self.assertEqual(response["actions"][0]["status"], expected_status)
            self.assertEqual(response["status"], "ok" if expected_status == "succeeded" else "failed")

    def test_no_discards_pending_draft_without_saving(self):
        from flask import session

        with self.flask_app.test_request_context("/"):
            session["chat_building_id"] = "BLD-DEMO-001"
            session["building_pending_defect"] = {"building_id": "BLD-DEMO-001"}
            with patch.object(ai_assistant, "discard_pending_defect") as discard, \
                    patch.object(ai_assistant, "commit_pending_defect") as commit:
                response = ai_assistant.respond_to_building_chat(
                    "BLD-DEMO-001",
                    [{"role": "user", "text": "NO"}],
                )

        self.assertEqual(response["actions"][0]["status"], "succeeded")
        self.assertIn("no defect record was saved", response["reply"])
        discard.assert_called_once()
        commit.assert_not_called()

    def test_simulated_status_is_distinct_from_success(self):
        action = ai_assistant._action_result(
            "physical_repair",
            "simulated",
            "No physical work was carried out.",
        )

        self.assertEqual(action["status"], "simulated")
        self.assertNotEqual(action["status"], "succeeded")

    def test_defect_draft_is_pending_and_cannot_target_another_building(self):
        from flask import session

        with self.flask_app.test_request_context("/"):
            session["chat_building_id"] = "BLD-DEMO-001"
            with patch.object(
                ai_assistant,
                "read_json",
                side_effect=[
                    [{"id": "BLD-DEMO-001", "name": "Selected building"}],
                    [{"id": "ZON-1", "building_id": "BLD-DEMO-001", "name": "Courtyard"}],
                ],
            ), patch.object(ai_assistant, "write_json") as write_json:
                staged = json.loads(
                    ai_assistant.prepare_defect_record(
                        "BLD-DEMO-001",
                        "ZON-1",
                        "Damp patch",
                        "Water ingress",
                        "Synthetic observation",
                        "Moderate",
                        "Medium",
                    )
                )

            self.assertEqual(staged["status"], "awaiting_confirmation")
            self.assertEqual(session["building_pending_defect"]["building_id"], "BLD-DEMO-001")
            write_json.assert_not_called()

            with patch.object(
                ai_assistant,
                "read_json",
                return_value=[{"id": "BLD-DEMO-002", "name": "Other building"}],
            ):
                rejected = json.loads(
                    ai_assistant.prepare_defect_record(
                        "BLD-DEMO-002",
                        "ZON-1",
                        "Damp patch",
                        "Water ingress",
                        "Synthetic observation",
                        "Moderate",
                        "Medium",
                    )
                )

            self.assertIn("error", rejected)
            self.assertEqual(session["building_pending_defect"]["building_id"], "BLD-DEMO-001")
