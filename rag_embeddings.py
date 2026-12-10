from typing import Any, List, Optional, Sequence

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


class LocalEmbeddingAdapter:
    def __init__(self, embedding_function: Optional[Any] = None):
        self._embedding_function = embedding_function or DefaultEmbeddingFunction()

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _embed(self, texts: Sequence[str]) -> List[List[float]]:
        batch = list(texts)
        if not batch:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in batch):
            raise ValueError("Embedding inputs must be non-empty strings.")

        embeddings = self._embedding_function(batch)
        if embeddings is None or len(embeddings) != len(batch):
            raise RuntimeError("The local embedding function returned an incomplete response.")

        vectors = []
        for embedding in embeddings:
            if len(embedding) == 0:
                raise RuntimeError("The local embedding function returned an empty vector.")
            vectors.append([float(value) for value in embedding])

        if len({len(vector) for vector in vectors}) != 1:
            raise RuntimeError("The local embedding function returned inconsistent vector dimensions.")
        return vectors
