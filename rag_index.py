import json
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
    stale_ids = existing_ids.difference(current_ids)
    if stale_ids:
        collection.delete(ids=sorted(stale_ids))

    return len(documents)


if __name__ == "__main__":
    count = build_index()
    print(f"Indexed {count} documents in {INDEX_DIR}.")
