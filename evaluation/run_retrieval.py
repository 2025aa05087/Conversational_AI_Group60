"""Measure building-scoped retrieval against manually labelled demo queries."""

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import chromadb

from evaluation.run_scenarios import index_files, sha256_file
from rag_embeddings import LocalEmbeddingAdapter
from rag_index import CORPUS_PATH, INDEX_DIR
from rag_retrieval import MAX_COSINE_DISTANCE, retrieve_for_building


ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = ROOT / "evaluation" / "retrieval_queries.json"


class RecordingCollection:
    def __init__(self, collection):
        self.collection = collection
        self.last_result = None

    def query(self, **kwargs):
        self.last_result = self.collection.query(**kwargs)
        return self.last_result


class RecordingClient:
    def __init__(self, client):
        self.client = client
        self.collection = None

    def get_collection(self, name):
        self.collection = RecordingCollection(self.client.get_collection(name))
        return self.collection


def summarize(results):
    returned = sum(len(result["returned_ids"]) for result in results)
    relevant = sum(
        len(set(result["returned_ids"]) & set(result["relevant_ids"]))
        for result in results
    )
    negatives = [result for result in results if not result["relevant_ids"]]
    positives = [result for result in results if result["relevant_ids"]]
    return {
        "precision_at_1": relevant / returned if returned else None,
        "relevant_returned": relevant,
        "total_returned": returned,
        "positive_queries": len(positives),
        "positive_queries_with_hit": sum(
            bool(set(result["returned_ids"]) & set(result["relevant_ids"]))
            for result in positives
        ),
        "negative_queries": len(negatives),
        "negative_false_accepts": sum(bool(result["returned_ids"]) for result in negatives),
        "raw_cross_building_results": sum(result["raw_cross_building_results"] for result in results),
        "raw_results": sum(result["raw_results"] for result in results),
    }


def run(repetitions):
    if repetitions < 1:
        raise ValueError("Repetitions must be greater than zero.")
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))["queries"]
    client = RecordingClient(chromadb.PersistentClient(path=str(INDEX_DIR)))
    embedder = LocalEmbeddingAdapter()
    results = []
    for repetition in range(1, repetitions + 1):
        for query in queries:
            started = time.perf_counter()
            retrieval = retrieve_for_building(
                query["building_id"], query["query"], n_results=1,
                client=client, embedding_adapter=embedder,
                include_application_records=False,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            raw = client.collection.last_result
            metadata = raw["metadatas"][0]
            results.append({
                **query,
                "repetition": repetition,
                "status": retrieval.status,
                "returned_ids": [document.id for document in retrieval.documents],
                "distances": [document.distance for document in retrieval.documents],
                "raw_results": len(metadata),
                "raw_cross_building_results": sum(
                    item.get("building_id") != query["building_id"] for item in metadata
                ),
                "latency_ms": elapsed_ms,
            })
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "chromadb": version("chromadb"),
            "embedding_model": "all-MiniLM-L6-v2",
            "max_cosine_distance": MAX_COSINE_DISTANCE,
            "k": 1,
            "repetitions": repetitions,
            "queries_sha256": sha256_file(QUERIES_PATH),
            "corpus_sha256": sha256_file(CORPUS_PATH),
            "index_files_sha256": index_files(),
        },
        "summary": summarize(results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    result = run(args.repetitions)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(result, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
