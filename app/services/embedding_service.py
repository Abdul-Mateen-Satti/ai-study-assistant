from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

# Lazy-loaded global model instance
_model_instance = None
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model() -> SentenceTransformer:
    """Singleton helper to ensure model is loaded into memory only once."""
    global _model_instance
    if _model_instance is None:
        _model_instance = SentenceTransformer(MODEL_NAME)
    return _model_instance


def generate_embeddings(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generates 384-dimensional vector embeddings for a list of chunk dicts in batch mode.
    Only chunk['text'] is sent to the embedding model.
    """
    if not chunks:
        return []

    model = get_embedding_model()

    # Extract ONLY the text strings for embedding
    texts = [chunk["text"] for chunk in chunks]

    # Batch compute vector representations
    embeddings = model.encode(texts, show_progress_bar=False)

    # Attach embedding list back to corresponding chunk metadata
    for idx, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[idx].tolist()

    return chunks