import httpx
from typing import List, Dict
from fastapi import HTTPException
from app.core.config import HF_TOKEN  # <--- Import directly from config!

API_URL = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"

def get_embedding_model():
    """Startup check log reflecting actual cloud API usage."""
    print("INFO:      Using Hugging Face Inference API for embeddings (cloud service active, no local model loaded).")


def _ensure_1d_vector(raw_embedding) -> List[float]:
    """Ensures raw Hugging Face embedding output is pooled/flattened to a 1D list of 384 floats."""
    if not isinstance(raw_embedding, list):
        raise ValueError("Invalid embedding response structure from Hugging Face.")

    # Handles token-level 3D list [[[0.1, ...], [0.2, ...]]]
    while isinstance(raw_embedding, list) and len(raw_embedding) > 0 and isinstance(raw_embedding[0], list):
        if isinstance(raw_embedding[0][0], list):
            token_count = len(raw_embedding)
            dim = len(raw_embedding[0])
            pooled = [0.0] * dim
            for token_vec in raw_embedding:
                for d in range(dim):
                    pooled[d] += token_vec[d]
            return [v / token_count for v in pooled]
        raw_embedding = raw_embedding[0]

    return [float(x) for x in raw_embedding]

def generate_embeddings(chunks: List[Dict]) -> List[Dict]:
    """Sends document chunks to Hugging Face to get embeddings during PDF upload."""
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN is missing from .env file.")

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    texts = [chunk["text"] for chunk in chunks]

    try:
        with httpx.Client() as client:
            response = client.post(API_URL, headers=headers, json={"inputs": texts}, timeout=60.0)
            response.raise_for_status()
            embeddings = response.json()
            
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503, 
            detail=f"Network error when connecting to Hugging Face: {e}"
        )
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=502, 
            detail=f"Hugging Face API returned error status: {e.response.status_code}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected LLM error: {str(e)}")

    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i]

    return chunks

def generate_single_embedding(text: str) -> List[float]:
    """Generates an embedding for a single query string."""
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN is missing from .env file.")

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    try:
        with httpx.Client() as client:
            response = client.post(API_URL, headers=headers, json={"inputs": [text]}, timeout=60.0)
            response.raise_for_status()
            raw_embeddings = response.json()
            # EXPLICIT CALL: Guarantees 384-float 1D array
            return _ensure_1d_vector(raw_embeddings[0])
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Network error: {e}")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Hugging Face API returned status {e.response.status_code}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")