import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from rag_retrieval import retrieve_for_building


class FakeEmbeddingAdapter:
    def embed_query(self, query):
        return [0.1, 0.2]


class BuildingRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.buildings_path = Path(self.temporary_directory.name) / "buildings.json"
        self.buildings_path.write_text(
            json.dumps([{"id": "BLD-DEMO-001"}, {"id": "BLD-DEMO-002"}]),
            encoding="utf-8",
        )
        self.collection = Mock()
        self.client = Mock()
        self.client.get_collection.return_value = self.collection

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _retrieve(self):
        return retrieve_for_building(
            "BLD-DEMO-001",
            "What is recorded?",
            buildings_path=self.buildings_path,
            embedding_adapter=FakeEmbeddingAdapter(),
            client=self.client,
        )

    def test_requires_a_registered_building_id(self):
        with self.assertRaisesRegex(ValueError, "Unknown building ID"):
            retrieve_for_building(
                "BLD-MISSING",
                "Question",
                buildings_path=self.buildings_path,
                client=self.client,
            )
        self.client.get_collection.assert_not_called()

    def test_queries_with_exact_building_filter_and_returns_source(self):
        self.collection.query.return_value = {
            "ids": [["doc-1"]],
            "documents": [["Synthetic courtyard details"]],
            "metadatas": [[{
                "building_id": "BLD-DEMO-001",
                "title": "Courtyard demo",
                "source_label": "Synthetic demo notes",
                "source_files": '["data/buildings.json"]',
                "is_demo": True,
            }]],
            "distances": [[0.65]],
        }

        result = self._retrieve()

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.documents[0].source_label, "Synthetic demo notes")
        self.collection.query.assert_called_once()
        self.assertEqual(
            self.collection.query.call_args.kwargs["where"],
            {"building_id": "BLD-DEMO-001"},
        )

    def test_rejects_results_from_other_buildings_even_if_returned_by_store(self):
        self.collection.query.return_value = {
            "ids": [["foreign-doc"]],
            "documents": [["Other building content"]],
            "metadatas": [[{
                "building_id": "BLD-DEMO-002",
                "title": "Other building",
                "source_label": "Synthetic demo notes",
                "source_files": "[]",
                "is_demo": True,
            }]],
            "distances": [[0.1]],
        }

        result = self._retrieve()

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.documents, [])

    def test_weak_matches_are_reported_as_insufficient(self):
        self.collection.query.return_value = {
            "ids": [["doc-1"]],
            "documents": [["Unrelated content"]],
            "metadatas": [[{
                "building_id": "BLD-DEMO-001",
                "title": "Demo",
                "source_label": "Synthetic demo notes",
                "source_files": "[]",
                "is_demo": True,
            }]],
            "distances": [[0.81]],
        }

        result = self._retrieve()

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.documents, [])

    def test_empty_results_are_reported_as_insufficient(self):
        self.collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        self.assertEqual(self._retrieve().status, "insufficient_evidence")
