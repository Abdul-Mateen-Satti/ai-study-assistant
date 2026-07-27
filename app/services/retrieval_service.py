import uuid
import chromadb
from fastapi import HTTPException
from app.services.embedding_service import generate_single_embedding

# Initialize local ChromaDB storage
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="pdf_chunks")

def store_chunks(chunks_with_embeddings: list):
    """Saves generated chunks and their embeddings into ChromaDB safely."""
    if not chunks_with_embeddings:
        return

    documents = [c["text"] for c in chunks_with_embeddings]
    embeddings = [c["embedding"] for c in chunks_with_embeddings]
    
    # Safe extraction: handles both nested c['metadata'] AND top-level c['page_number']
    metadatas = []
    for c in chunks_with_embeddings:
        nested_meta = c.get("metadata", {}) if isinstance(c.get("metadata"), dict) else {}
        
        page_num = c.get("page_number") or nested_meta.get("page_number") or 1
        fname = c.get("filename") or nested_meta.get("filename") or "unknown.pdf"
        
        metadatas.append({
            "page_number": page_num,
            "filename": fname
        })
        
    ids = [str(uuid.uuid4()) for _ in chunks_with_embeddings]

    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

def retrieve_relevant_chunks(question: str, top_k: int = 5):
    """Queries ChromaDB and returns relevant chunks safely."""
    try:
        # 1. Convert user's question to a vector
        question_embedding = generate_single_embedding(question)
        
        # 2. Query ChromaDB
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=top_k
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error performing vector retrieval: {str(e)}"
        )
    
    # 3. Safely format and return results
    relevant_chunks = []
    
    # Check that ChromaDB returned non-empty results
    if results and results.get('documents') and len(results['documents']) > 0 and results['documents'][0]:
        docs = results['documents'][0]
        
        # Note: ChromaDB uses 'metadatas' (plural!)
        metas = results['metadatas'][0] if (results.get('metadatas') and len(results['metadatas']) > 0) else []

        for i in range(len(docs)):
            meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
            chunk_data = {
                "text": docs[i],
                "page_number": meta.get("page_number", 1),
                "filename": meta.get("filename", "unknown.pdf")
            }
            relevant_chunks.append(chunk_data)
            
    return relevant_chunks