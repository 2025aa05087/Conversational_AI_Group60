import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple

import chromadb

from rag_embeddings import LocalEmbeddingAdapter
from rag_index import COLLECTION_NAME, INDEX_DIR


BASE_DIR = Path(__file__).resolve().parent
BUILDINGS_PATH = BASE_DIR / "data" / "buildings.json"
MAX_COSINE_DISTANCE = 0.80


@dataclass(frozen=True)
class RetrievedDocument:
    id: str
    title: str
    content: str
    source_label: str
    source_files: Tuple[str, ...]
    is_demo: bool
    distance: float


@dataclass(frozen=True)
class RetrievalResult:
    status: str
    documents: List[RetrievedDocument]


def _registered_building_ids(path: Path) -> Set[str]:
    try:
        buildings = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to load registered buildings from {path}: {error}") from error
    if not isinstance(buildings, list):
        raise ValueError("The registered buildings file must contain a JSON array.")
    building_ids = set()
    for building in buildings:
        if not isinstance(building, dict) or not isinstance(building.get("id"), str):
            raise ValueError("Each registered building must have a string ID.")
        building_id = building["id"].strip()
        if not building_id:
            raise ValueError("Each registered building must have a non-empty ID.")
        if building_id in building_ids:
            raise ValueError(f"Duplicate registered building ID: {building_id}")
        building_ids.add(building_id)
    return building_ids


def retrieve_for_building(
    building_id: str,
    query: str,
    n_results: int = 3,
    buildings_path: Path = BUILDINGS_PATH,
    index_path: Path = INDEX_DIR,
    embedding_adapter: Optional[Any] = None,
    client: Optional[Any] = None,
) -> RetrievalResult:
    if not isinstance(building_id, str) or not building_id.strip():
        raise ValueError("A registered building ID is required.")
    if building_id not in _registered_building_ids(buildings_path):
        raise ValueError(f"Unknown building ID: {building_id}")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty query is required.")
    if n_results < 1:
        raise ValueError("n_results must be greater than zero.")

    persistent_client = (
        client if client is not None else chromadb.PersistentClient(path=str(index_path))
    )
    collection = persistent_client.get_collection(COLLECTION_NAME)
    embedder = embedding_adapter if embedding_adapter is not None else LocalEmbeddingAdapter()
    result = collection.query(
        query_embeddings=[embedder.embed_query(query)],
        n_results=n_results,
        where={"building_id": building_id},
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    contents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    if not (len(ids) == len(contents) == len(metadatas) == len(distances)):
        raise RuntimeError("ChromaDB returned incomplete retrieval results.")

    documents = []
    for document_id, content, metadata, distance in zip(ids, contents, metadatas, distances):
        if metadata.get("building_id") != building_id or distance > MAX_COSINE_DISTANCE:
            continue
        source_label = metadata.get("source_label")
        serialized_sources = metadata.get("source_files")
        if not isinstance(source_label, str) or not source_label.strip():
            raise RuntimeError(f"Retrieved document {document_id} has no source label.")
        title = metadata.get("title")
        is_demo = metadata.get("is_demo")
        if not isinstance(title, str) or not title.strip():
            raise RuntimeError(f"Retrieved document {document_id} has no title.")
        if not isinstance(is_demo, bool):
            raise RuntimeError(f"Retrieved document {document_id} has no demo marker.")
        try:
            source_files = json.loads(serialized_sources)
        except (TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Retrieved document {document_id} has invalid source files.") from error
        if not isinstance(source_files, list) or not all(
            isinstance(source, str) for source in source_files
        ):
            raise RuntimeError(f"Retrieved document {document_id} has invalid source files.")
        documents.append(
            RetrievedDocument(
                id=document_id,
                title=title,
                content=content,
                source_label=source_label,
                source_files=tuple(source_files),
                is_demo=is_demo,
                distance=float(distance),
            )
        )

    return RetrievalResult(
        status="ok" if documents else "insufficient_evidence",
        documents=documents,
    )
