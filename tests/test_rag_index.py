import json
import tempfile
import unittest
from pathlib import Path

import chromadb

from rag_index import COLLECTION_NAME, build_index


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
