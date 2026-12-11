import unittest
from unittest.mock import Mock, patch

from rag_embeddings import LocalEmbeddingAdapter


class LocalEmbeddingAdapterTests(unittest.TestCase):
    def setUp(self):
        self.embedding_function = Mock(return_value=[[1.0, 2.0], [3.0, 4.0]])

    def test_document_embeddings_use_local_function(self):
        adapter = LocalEmbeddingAdapter(embedding_function=self.embedding_function)

        vectors = adapter.embed_documents(["building details", "inspection notes"])

        self.assertEqual(vectors, [[1.0, 2.0], [3.0, 4.0]])
        self.embedding_function.assert_called_once_with(["building details", "inspection notes"])

    def test_query_embedding_uses_local_function(self):
        adapter = LocalEmbeddingAdapter(
            embedding_function=Mock(return_value=[[5.0, 6.0]])
        )

        self.assertEqual(adapter.embed_query("What is recorded about the courtyard?"), [5.0, 6.0])

    def test_empty_batch_does_not_call_function(self):
        adapter = LocalEmbeddingAdapter(embedding_function=self.embedding_function)

        self.assertEqual(adapter.embed_documents([]), [])
        self.embedding_function.assert_not_called()

    def test_default_embedding_function_is_created_lazily(self):
        fake_function = Mock(return_value=[[1.0, 2.0]])
        with patch("rag_embeddings.DefaultEmbeddingFunction", return_value=fake_function) as factory:
            adapter = LocalEmbeddingAdapter()
            factory.assert_called_once_with()
            self.assertEqual(adapter.embed_query("query"), [1.0, 2.0])

    def test_empty_text_is_rejected(self):
        adapter = LocalEmbeddingAdapter(embedding_function=self.embedding_function)

        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            adapter.embed_documents([""])

    def test_incomplete_embeddings_are_rejected(self):
        adapter = LocalEmbeddingAdapter(embedding_function=Mock(return_value=[]))

        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            adapter.embed_documents(["building details"])

    def test_inconsistent_vector_dimensions_are_rejected(self):
        adapter = LocalEmbeddingAdapter(
            embedding_function=Mock(return_value=[[1.0], [2.0, 3.0]])
        )

        with self.assertRaisesRegex(RuntimeError, "inconsistent"):
            adapter.embed_documents(["first", "second"])


if __name__ == "__main__":
    unittest.main()
