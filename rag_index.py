import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from rag_embeddings import LocalEmbeddingAdapter


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CORPUS_PATH = DATA_DIR / "rag_documents.json"
INDEX_DIR = DATA_DIR / "chroma"
COLLECTION_NAME = "heritage_demo"
INDEX_BATCH_SIZE = 32
RECORD_PREFIX = "record-building-"


class IndexSyncError(RuntimeError):
    """Records were saved, but their search index could not be updated."""


def load_corpus(path: Path = CORPUS_PATH) -> List[Dict[str, Any]]:
    try:
        documents = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to load RAG corpus from {path}: {error}") from error

    if not isinstance(documents, list):
        raise ValueError("The RAG corpus must be a JSON array.")

    seen_ids = set()
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Each RAG corpus entry must be an object.")
        for field in ("id", "building_id", "title", "content", "source_label"):
            if not isinstance(document.get(field), str) or not document[field].strip():
                raise ValueError(f"Each RAG corpus entry must have a non-empty {field}.")
        if document["id"] in seen_ids:
            raise ValueError(f"Duplicate RAG document ID: {document['id']}")
        seen_ids.add(document["id"])
        if not isinstance(document.get("source_files"), list):
            raise ValueError(f"RAG document {document['id']} must have a source_files list.")
        if not isinstance(document.get("is_demo"), bool):
            raise ValueError(f"RAG document {document['id']} must have a boolean is_demo marker.")

    return documents


def _metadata(document: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "building_id": document["building_id"],
        "title": document["title"],
        "source_label": document["source_label"],
        "source_files": json.dumps(document["source_files"], ensure_ascii=False),
        "source_type": str(document.get("source_type", "unspecified")),
        "is_demo": document["is_demo"],
    }


def build_index(
    corpus_path: Path = CORPUS_PATH,
    persist_directory: Path = INDEX_DIR,
    embedding_adapter: Optional[Any] = None,
    client: Optional[Any] = None,
    batch_size: int = INDEX_BATCH_SIZE,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    documents = load_corpus(corpus_path)
    persist_directory.mkdir(parents=True, exist_ok=True)
    persistent_client = client or chromadb.PersistentClient(path=str(persist_directory))
    collection = persistent_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    embedder = embedding_adapter or LocalEmbeddingAdapter()
    current_ids = [document["id"] for document in documents]

    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        collection.upsert(
            ids=[document["id"] for document in batch],
            documents=[document["content"] for document in batch],
            metadatas=[_metadata(document) for document in batch],
            embeddings=embedder.embed_documents([document["content"] for document in batch]),
        )

    existing_ids = set(collection.get(include=[])["ids"])
    stale_ids = {
        document_id for document_id in existing_ids.difference(current_ids)
        if not document_id.startswith(RECORD_PREFIX)
    }
    if stale_ids:
        collection.delete(ids=sorted(stale_ids))

    return len(documents)


def sync_records_index(
    data_directory: Path = DATA_DIR,
    persist_directory: Path = INDEX_DIR,
    embedding_adapter: Optional[Any] = None,
    client: Optional[Any] = None,
) -> int:
    """Synchronize building, zone and defect records into the demo index."""
    records = {}
    for kind in ("buildings", "zones", "defects"):
        path = data_directory / f"{kind}.json"
        try:
            records[kind] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise IndexSyncError(f"Unable to read {path.name} for indexing.") from error
        if not isinstance(records[kind], list):
            raise IndexSyncError(f"{path.name} must contain a list of records.")

    documents = []
    for building in records["buildings"]:
        building_id = building["id"]
        zones = [z for z in records["zones"] if z.get("building_id") == building_id]
        zone_ids = {z["id"] for z in zones}
        defects = [d for d in records["defects"] if d.get("zone_id") in zone_ids]
        details = [
            f"Building: {building.get('name', '')}.",
            f"Location: {building.get('location', '')}.",
            f"Description: {building.get('description', '')}.",
        ]
        details.append("Recorded zones: " + (
            "; ".join(
                f"{zone.get('name', '')}: {zone.get('description', '')}" for zone in zones
            ) if zones else "None."
        ))
        details.append("Recorded defects: " + (
            "; ".join(
                f"{defect.get('title', '')}: {defect.get('description', '')}"
                for defect in defects
            ) if defects else "None."
        ))
        content = "\n".join(details)
        documents.append({
            "id": RECORD_PREFIX + building_id,
            "content": content,
            "metadata": {
                "building_id": building_id,
                "title": f"Application records for {building.get('name', building_id)}",
                "source_label": "Application records; not independently verified",
                "source_files": json.dumps([
                    "data/buildings.json", "data/zones.json", "data/defects.json"
                ]),
                "source_type": "application_records",
                "is_demo": False,
                "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            },
        })

    persist_directory.mkdir(parents=True, exist_ok=True)
    persistent_client = client or chromadb.PersistentClient(path=str(persist_directory))
    collection = persistent_client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    existing = collection.get(include=["metadatas"])
    hashes = {
        document_id: (metadata or {}).get("content_hash")
        for document_id, metadata in zip(existing["ids"], existing["metadatas"])
        if document_id.startswith(RECORD_PREFIX)
    }
    changed = [
        document for document in documents
        if hashes.get(document["id"]) != document["metadata"]["content_hash"]
    ]
    if changed:
        embedder = embedding_adapter or LocalEmbeddingAdapter()
        for start in range(0, len(changed), INDEX_BATCH_SIZE):
            batch = changed[start : start + INDEX_BATCH_SIZE]
            collection.upsert(
                ids=[document["id"] for document in batch],
                documents=[document["content"] for document in batch],
                metadatas=[document["metadata"] for document in batch],
                embeddings=embedder.embed_documents([document["content"] for document in batch]),
            )
    stale_ids = set(hashes).difference(document["id"] for document in documents)
    if stale_ids:
        collection.delete(ids=sorted(stale_ids))
    return len(documents)


def sync_saved_records() -> None:
    try:
        sync_records_index()
    except (chromadb.errors.ChromaError, OSError, RuntimeError, sqlite3.Error, ValueError, KeyError) as error:
        raise IndexSyncError(
            "The record was saved, but the search index could not be updated. "
            "Retry building chat after resolving the indexing error."
        ) from error


if __name__ == "__main__":
    count = build_index()
    print(f"Indexed {count} documents in {INDEX_DIR}.")
