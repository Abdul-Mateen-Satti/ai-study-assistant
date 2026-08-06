from fastapi import HTTPException
from app.services.embedding_service import generate_single_embedding
from app.services.vector_store_service import collection  # reuse the SAME collection


# This function retrieves the most relevant chunks from ChromaDB based on the user's question.



def retrieve_relevant_chunks(question: str, top_k: int = 5):
    try:
        question_embedding = generate_single_embedding(question)
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=top_k
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error performing vector retrieval: {str(e)}"
        )

    relevant_chunks = []
    if results and results.get('documents') and results['documents'][0]:
        docs = results['documents'][0]
        metas = results['metadatas'][0] if results.get('metadatas') else []
        for i in range(len(docs)):
            meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
            relevant_chunks.append({
                "text": docs[i],
                "metadata": meta,   # keep the full metadata dict, matching what main.py expects
            })

    return relevant_chunks