
import torch
import numpy as np
from sentence_transformers import SentenceTransformer


class MultilingualEmbedder:
    """
    Encode multilingual queries and English passages
    into normalized vector representations.
    """

    def __init__(
        self,
        model_name="intfloat/multilingual-e5-small",
        batch_size=16,
        max_seq_length=256
    ):
        # Automatically select GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.batch_size = batch_size

        # Load the pretrained multilingual E5 model
        self.model = SentenceTransformer(
            model_name,
            device=self.device
        )

        # Limit sequence length to control memory usage
        self.model.max_seq_length = max_seq_length

        print(f"Model loaded: {model_name}")
        print(f"Device: {self.device}")
        print(f"Embedding dimension: {self.model.get_embedding_dimension()}")

    def encode_queries(self, queries):
        """
        Encode queries in English, French, or Arabic.
        """
        if not queries:
            raise ValueError("The query list cannot be empty.")

        if not all(isinstance(q, str) and q.strip() for q in queries):
            raise ValueError("Every query must be a non-empty string.")

        # E5 requires the 'query:' prefix
        formatted_queries = [
            f"query: {query.strip()}" for query in queries
        ]

        embeddings = self.model.encode(
            formatted_queries,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings.astype(np.float32)

    def encode_passages(self, passages):
        """
        Encode English document passages.
        """
        if not passages:
            raise ValueError("The passage list cannot be empty.")

        if not all(isinstance(p, str) and p.strip() for p in passages):
            raise ValueError("Every passage must be a non-empty string.")

        # E5 requires the 'passage:' prefix
        formatted_passages = [
            f"passage: {passage.strip()}" for passage in passages
        ]

        embeddings = self.model.encode(
            formatted_passages,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings.astype(np.float32)
