from groq import Groq, RateLimitError, APIConnectionError
from fastapi import HTTPException
from app.core.config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

def generate_answer(question: str, context_chunks: list) -> str:
    """Sends context and user question to Groq (Llama 3.1 8B Instant)."""
    # Refuse early if ChromaDB returned no chunks
    if not context_chunks:
        return "I cannot answer this based on the provided document."

    # Join chunk texts into a single context block
    context_text = "\n\n".join([f"--- Chunk {i+1} ---\n{c['text']}" for i, c in enumerate(context_chunks)])

    system_prompt = (
        "You are an AI assistant for answering questions based ONLY on the provided context.\n"
        "If the context does not contain enough information to answer the question, "
        "respond EXACTLY with: 'I cannot answer this based on the provided document.'\n"
        "Do not use external knowledge or attempt to extrapolate beyond the given text."
    )

    user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}"

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )
        
        # Verify valid choice structure
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content.strip()
        
        return "I cannot answer this based on the provided document."

    except (RateLimitError, APIConnectionError) as e:
        raise HTTPException(
            status_code=503, 
            detail=f"LLM API service temporarily unavailable: {str(e)}"
        )
    except Exception as e:
        # Fallback catch-all exception requested by mentor
        raise HTTPException(
            status_code=500, 
            detail=f"Unexpected LLM generation error: {str(e)}"
        )