import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import app as application
from rag_index import IndexSyncError


class BuildingChatEndpointTests(unittest.TestCase):
    def setUp(self):
        self.app = application.app
        self.app.config.update(TESTING=True, SECRET_KEY="test-secret")
        self.client = self.app.test_client()
        self.handler = Mock(side_effect=lambda _building_id, _history: {"reply": "Answer"})
        self.original_handler = self.app.config.get("CHAT_RESPONSE_HANDLER")
        self.app.config["CHAT_RESPONSE_HANDLER"] = self.handler

    def tearDown(self):
        if self.original_handler is None:
            self.app.config.pop("CHAT_RESPONSE_HANDLER", None)
        else:
            self.app.config["CHAT_RESPONSE_HANDLER"] = self.original_handler

    def _post(self, building_id, message):
        return self.client.post(
            "/api/chat",
            json={"building_id": building_id, "message": message},
        )

    def test_missing_building_requests_selection_before_chat(self):
        response = self.client.post("/api/chat", json={"message": "Tell me about it"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "clarification_required")
        self.assertTrue(response.json["buildings"])
        self.handler.assert_not_called()

    def test_invalid_building_id_is_rejected(self):
        response = self._post("BLD-UNKNOWN", "Tell me about the building")

        self.assertEqual(response.status_code, 404)
        self.handler.assert_not_called()

    def test_follow_up_receives_prior_turns_in_same_building(self):
        self._post("BLD-DEMO-001", "Tell me about the courtyard")
        self._post("BLD-DEMO-001", "What about the drain?")

        history = self.handler.call_args_list[1].args[1]
        self.assertEqual(
            history,
            [
                {"role": "user", "text": "Tell me about the courtyard"},
                {"role": "assistant", "text": "Answer"},
                {"role": "user", "text": "What about the drain?"},
            ],
        )

    def test_switching_buildings_does_not_send_previous_history(self):
        self._post("BLD-DEMO-001", "First building question")
        self._post("BLD-DEMO-002", "Second building question")

        history = self.handler.call_args_list[1].args[1]
        self.assertEqual(
            history,
            [{"role": "user", "text": "Second building question"}],
        )

    def test_ambiguous_named_building_requests_clarification(self):
        duplicate_buildings = [
            {"id": "BLD-A", "name": "Demo Hall"},
            {"id": "BLD-B", "name": "Demo Hall"},
        ]
        with patch.object(application, "read_data", return_value=duplicate_buildings):
            response = self._post("BLD-A", "What is recorded for Demo Hall?")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "clarification_required")
        self.handler.assert_not_called()

    def test_other_demo_building_name_without_suffix_requests_switch(self):
        response = self._post("BLD-DEMO-001", "What defects are recorded at Deccan Civic Hall?")

        self.assertEqual(response.json["status"], "clarification_required")
        self.assertIn("switch", response.json["reply"].casefold())
        self.handler.assert_not_called()

    def test_building_name_does_not_match_inside_another_word(self):
        with patch.object(application, "read_data", return_value=[
            {"id": "BLD-A", "name": "Hall"},
            {"id": "BLD-B", "name": "Manor"},
        ]):
            response = self._post("BLD-B", "What happened in the hallway?")

        self.assertEqual(response.json["reply"], "Answer")

    def test_chat_page_renders_building_selector_sources_notice_and_building_link(self):
        response = self.client.get("/building-chat?building_id=BLD-DEMO-001")
        detail = self.client.get("/buildings/BLD-DEMO-001")

        self.assertEqual(response.status_code, 200)
        self.assertIn('id="building-selector"', response.get_data(as_text=True))
        self.assertIn("synthetic and illustrative", response.get_data(as_text=True))
        self.assertIn("BLD-DEMO-001", response.get_data(as_text=True))
        self.assertEqual(detail.status_code, 200)
        self.assertIn("Ask Building RAG about this building", detail.get_data(as_text=True))

    def test_upstream_assistant_remains_available_separately(self):
        response = self.client.get("/chat")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Heritage assistant", response.get_data(as_text=True))
        with patch.object(application, "ask_gemini", return_value="Upstream answer") as ask:
            response = self.client.post("/chat/send", json={"message": "List buildings"})
        self.assertEqual(response.json["reply"], "Upstream answer")
        ask.assert_called_once()

    def test_building_and_upstream_drafts_are_separate(self):
        with self.client.session_transaction() as session:
            session["chat_building_id"] = "BLD-DEMO-001"
            session["building_pending_defect"] = {"building_id": "BLD-DEMO-001"}
        with patch.object(application, "ask_gemini", return_value="No upstream draft"):
            response = self.client.post("/chat/send", json={"message": "YES"})
        self.assertEqual(response.json["reply"], "No upstream draft")
        with self.client.session_transaction() as session:
            self.assertIn("building_pending_defect", session)

    def test_saving_building_triggers_record_index_sync(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_directory = Path(temporary_directory)
            with patch.object(application, "DATA_DIR", data_directory), patch.object(
                application, "sync_saved_records"
            ) as sync_records:
                response = self.client.post(
                    "/buildings",
                    data={
                        "name": "New Test Hall",
                        "location": "Test district",
                        "description": "A test building",
                    },
                )
                saved_buildings = json.loads(
                    (data_directory / "buildings.json").read_text(encoding="utf-8")
                )

        self.assertEqual(response.status_code, 302)
        sync_records.assert_called_once_with()
        self.assertEqual(len(saved_buildings), 1)
        self.assertEqual(saved_buildings[0]["name"], "New Test Hall")

    def test_index_sync_failure_warns_after_saving_building(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_directory = Path(temporary_directory)
            with patch.object(application, "DATA_DIR", data_directory), patch.object(
                application,
                "sync_saved_records",
                side_effect=IndexSyncError("Index update failed"),
            ):
                response = self.client.post(
                    "/buildings",
                    data={
                        "name": "Saved Despite Index Failure",
                        "location": "Test district",
                        "description": "A test building",
                    },
                    follow_redirects=True,
                )
                saved_buildings = json.loads(
                    (data_directory / "buildings.json").read_text(encoding="utf-8")
                )

        self.assertEqual(response.status_code, 200)
        self.assertIn("Index update failed", response.get_data(as_text=True))
        self.assertEqual(saved_buildings[0]["name"], "Saved Despite Index Failure")
