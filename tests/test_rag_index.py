import json
import tempfile
import unittest
from pathlib import Path

import chromadb

from rag_index import COLLECTION_NAME, RECORD_PREFIX, build_index, sync_records_index


class FakeEmbeddingAdapter:
    def embed_documents(self, texts):
        return [[float(index + 1), 1.0] for index, _ in enumerate(texts)]


class BuildIndexTests(unittest.TestCase):
    def test_rebuild_is_idempotent_and_persists_documents(self):
        corpus = [
            {
                "id": "demo-1",
                "building_id": "BLD-DEMO-001",
                "title": "Synthetic courtyard notes",
                "content": "Fictional details about the courtyard.",
                "source_label": "Synthetic demo notes",
                "source_files": ["data/buildings.json"],
                "source_type": "synthetic",
                "is_demo": True,
            },
            {
                "id": "demo-2",
                "building_id": "BLD-DEMO-002",
                "title": "Synthetic hall notes",
                "content": "Fictional details about the hall.",
                "source_label": "Synthetic demo notes",
                "source_files": ["data/buildings.json"],
                "source_type": "synthetic",
                "is_demo": True,
            },
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            corpus_path = root / "corpus.json"
            corpus_path.write_text(json.dumps(corpus), encoding="utf-8")
            index_path = root / "index"

            first_count = build_index(
                corpus_path=corpus_path,
                persist_directory=index_path,
                embedding_adapter=FakeEmbeddingAdapter(),
            )
            second_count = build_index(
                corpus_path=corpus_path,
                persist_directory=index_path,
                embedding_adapter=FakeEmbeddingAdapter(),
            )

            reopened_client = chromadb.PersistentClient(path=str(index_path))
            collection = reopened_client.get_collection(COLLECTION_NAME)
            stored = collection.get(include=["documents", "metadatas"])
            results = collection.query(
                query_embeddings=[[1.0, 0.0]],
                n_results=1,
                where={"building_id": "BLD-DEMO-001"},
            )

        self.assertEqual(first_count, 2)
        self.assertEqual(second_count, 2)
        self.assertEqual(set(stored["ids"]), {"demo-1", "demo-2"})
        self.assertEqual(results["ids"][0], ["demo-1"])
        self.assertIn("Fictional details", results["documents"][0][0])

    def test_record_sync_creates_updates_and_removes_records_without_deleting_corpus(self):
        synthetic_corpus = [
            {
                "id": "demo-1",
                "building_id": "BLD-DEMO-001",
                "title": "Synthetic courtyard notes",
                "content": "Fictional details about the courtyard.",
                "source_label": "Synthetic demo notes",
                "source_files": ["data/buildings.json"],
                "source_type": "synthetic",
                "is_demo": True,
            }
        ]
        initial_records = {
            "buildings": [
                {"id": "BLD-APP-001", "name": "North Hall", "location": "North", "description": "Original description"},
                {"id": "BLD-APP-002", "name": "South Hall", "location": "South", "description": "To be removed"},
            ],
            "zones": [
                {"id": "ZON-001", "building_id": "BLD-APP-001", "name": "Courtyard", "description": "Original zone"},
                {"id": "ZON-002", "building_id": "BLD-APP-002", "name": "Entry", "description": "Old zone"},
            ],
            "defects": [
                {"id": "DEF-001", "zone_id": "ZON-001", "title": "Crack", "description": "Original defect"},
                {"id": "DEF-002", "zone_id": "ZON-002", "title": "Leak", "description": "Old defect"},
            ],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            corpus_path = root / "corpus.json"
            corpus_path.write_text(json.dumps(synthetic_corpus), encoding="utf-8")
            index_path = root / "index"
            client = chromadb.PersistentClient(path=str(index_path))
            embedder = FakeEmbeddingAdapter()
            build_index(
                corpus_path=corpus_path,
                persist_directory=index_path,
                embedding_adapter=embedder,
                client=client,
            )
            for kind, records in initial_records.items():
                (root / f"{kind}.json").write_text(json.dumps(records), encoding="utf-8")

            self.assertEqual(
                sync_records_index(
                    data_directory=root,
                    persist_directory=index_path,
                    embedding_adapter=embedder,
                    client=client,
                ),
                2,
            )
            collection = client.get_collection(COLLECTION_NAME)
            initial = collection.get(include=["documents", "metadatas"])
            initial_documents = dict(zip(initial["ids"], initial["documents"]))
            initial_metadata = dict(zip(initial["ids"], initial["metadatas"]))

            self.assertEqual(
                set(initial["ids"]),
                {"demo-1", f"{RECORD_PREFIX}BLD-APP-001", f"{RECORD_PREFIX}BLD-APP-002"},
            )
            self.assertIn("Original description", initial_documents[f"{RECORD_PREFIX}BLD-APP-001"])
            self.assertEqual(
                initial_metadata[f"{RECORD_PREFIX}BLD-APP-001"]["source_type"],
                "application_records",
            )
            self.assertEqual(initial_metadata["demo-1"]["source_type"], "synthetic")

            updated_records = {
                "buildings": [
                    {"id": "BLD-APP-001", "name": "North Hall", "location": "North", "description": "Updated description"},
                ],
                "zones": [
                    {"id": "ZON-001", "building_id": "BLD-APP-001", "name": "Courtyard", "description": "Updated zone"},
                ],
                "defects": [
                    {"id": "DEF-001", "zone_id": "ZON-001", "title": "Crack", "description": "Updated defect"},
                ],
            }
            for kind, records in updated_records.items():
                (root / f"{kind}.json").write_text(json.dumps(records), encoding="utf-8")

            self.assertEqual(
                sync_records_index(
                    data_directory=root,
                    persist_directory=index_path,
                    embedding_adapter=embedder,
                    client=client,
                ),
                1,
            )
            updated = collection.get(include=["documents", "metadatas"])
            updated_documents = dict(zip(updated["ids"], updated["documents"]))

        self.assertEqual(set(updated["ids"]), {"demo-1", f"{RECORD_PREFIX}BLD-APP-001"})
        self.assertIn("Updated description", updated_documents[f"{RECORD_PREFIX}BLD-APP-001"])
        self.assertIn("Updated zone", updated_documents[f"{RECORD_PREFIX}BLD-APP-001"])
        self.assertIn("Updated defect", updated_documents[f"{RECORD_PREFIX}BLD-APP-001"])
        self.assertEqual(updated_documents["demo-1"], initial_documents["demo-1"])
