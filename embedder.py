"""Sentence embeddings, loaded lazily. Retrieval falls back to word overlap without them."""
import os

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model=None):
        self.name = model or os.environ.get("EMBEDDING_MODEL") or DEFAULT_MODEL
        self._model = None
        self.error = None

    def encode(self, texts):
        """Return normalised vectors, or None if the model cannot be loaded."""
        if self.error:
            return None
        try:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.name, device="cpu")
            return self._model.encode(list(texts), normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            self.error = type(exc).__name__
            return None
