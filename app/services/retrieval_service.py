from typing import List, Dict, Any
from app.services.embedding_service import get_embedding_model
from app.services.vector_store_service import collection

def retrieve_relevant_chunks(question: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Converts a question into a vector and searches ChromaDB for the closest matching chunks.
    """
    # 1. Load model and embed the question
    model = get_embedding_model()
    
    # model.encode returns a numpy array, we convert it to a flat python list
    question_embedding = model.encode([question])[0].tolist()
    
    # 2. Query ChromaDB for the nearest vectors
    # By default, Chroma uses cosine distance / L2 distance to find nearest matches
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )
    
    # 3. Format the results into a clean list of dictionaries
    retrieved_chunks = []
    
    # Chroma returns a dictionary of lists of lists: {"documents": [["chunk1", "chunk2"]]}
    if results["ids"] and len(results["ids"]) > 0:
        for i in range(len(results["ids"][0])):
            retrieved_chunks.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                # 'distances' indicates how close the match is (lower is closer)
                "distance": results["distances"][0][i] if "distances" in results else None
            })
            
    return retrieved_chunks