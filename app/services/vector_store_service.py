import chromadb
from pathlib import Path
from typing import List, Dict, Any

# 1. Correct Path Resolution
# .parent (services) -> .parent (app) -> .parent (root)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
CHROMA_DB_DIR = BASE_DIR / "data" / "chroma"
COLLECTION_NAME = "study_assistant_docs"

# 2. Initialize Persistent Client
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))

# 3. CRITICAL FIX: Use get_or_create_collection so it doesn't crash on startup!
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def store_chunks(chunks: List[Dict[str, Any]]) -> None:
    """
    Takes enriched chunks (with embeddings) and stores them in ChromaDB.
    """
    if not chunks:
        return

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(chunk["id"])
        embeddings.append(chunk["embedding"])
        documents.append(chunk["text"])
        
        metadatas.append({
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
            "filename": chunk.get("filename", "unknown")
        })

    # Add to ChromaDB in one batch
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )