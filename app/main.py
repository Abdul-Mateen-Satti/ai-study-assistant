import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException, status
from pydantic import BaseModel , Field
from fastapi.staticfiles import StaticFiles
from typing import Optional

# Import your services
from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import chunk_text
from app.services.embedding_service import generate_embeddings, get_embedding_model
# NEW: Import the ChromaDB storage function
from app.services.vector_store_service import store_chunks , list_documents
from app.services.retrieval_service import retrieve_relevant_chunks 
from app.services.llm_service import generate_answer


os.makedirs("static", exist_ok=True)


# 1. Define Modern FastAPI Lifespan Context Manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    # RUNS ON STARTUP: Pre-load the embedding model into RAM
    get_embedding_model()
    
    yield  # Application receives requests here
    
    # RUNS ON SHUTDOWN
    print("\n[SHUTDOWN] Cleaning up resources...")

# 2. Pass lifespan to FastAPI initialization
app = FastAPI(lifespan=lifespan)

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data"
MAX_FILE_SIZE = 3 * 1024 * 1024  # 3MB limit


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile):
    # Validation A: Extension check
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Invalid file type. Only PDF files are allowed.",
        )

    # Validation B: Size check BEFORE processing starts
    if file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File is too large. Maximum allowed size is {MAX_FILE_SIZE / (1024 * 1024)}MB.",
        )

    # Generate filenames and paths
    safe_original_name = Path(file.filename).name
    extension = Path(safe_original_name).suffix.lower()
    unique_filename = f"{uuid.uuid4()}{extension}"
    destination_path = UPLOAD_DIR / unique_filename
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Save file to disk
        with open(destination_path, "wb") as buffer:
            while chunk := await file.read(64 * 1024):
                buffer.write(chunk)

        # Step 2: Extract text per page
        parsed_pages = extract_text_from_pdf(destination_path)

        # Step 3: Chunk text
        chunks = chunk_text(
            parsed_pages,
            filename=unique_filename,
            original_filename=file.filename,
            chunk_size=1000,
            overlap=200,
        )

        # Step 4: Generate 384-dim embeddings 
        enriched_chunks = generate_embeddings(chunks)
        
        # Step 5: Store in ChromaDB (NEW)
        store_chunks(enriched_chunks)

    except HTTPException:
        if destination_path.exists():
            destination_path.unlink()
        raise

    except Exception as e:
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))

    # NEW: Cleaned up JSON response (No more giant lists of embeddings!)
    return {
        "filename": unique_filename,
        "original_filename": file.filename,
        "total_pages": len(parsed_pages),
        "chunks_stored": len(enriched_chunks),
        "status": "Success: File processed and stored in ChromaDB."
    }

# Define the expected JSON payload shape
class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)  # must be between 1 and 20
    document_filename: Optional[str] = None  # the UUID filename, not original

# ... (keep your existing endpoints like /upload here) ...

@app.post("/ask")
async def ask_question(request: AskRequest):
    """
    Retrieves relevant chunks and generates an LLM answer based ONLY on that context.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
        
    try:
        # 1. Fetch matching chunks from ChromaDB
        relevant_chunks = retrieve_relevant_chunks(
            question=request.question, 
            top_k=request.top_k,
            document_filename=request.document_filename
        )
        
        # 2. Handle the case where no context is found
        if not relevant_chunks:
            return {
                "question": request.question,
                "answer": "I cannot answer this based on the provided document.",
                "citations": ""
            }
            
        # 3. Generate the answer using LLM (Groq)
        llm_answer = generate_answer(request.question, relevant_chunks)
        
        # Suppress citations if the LLM triggered a refusal
        REFUSAL_STRING = "I cannot answer this based on the provided document."
        if llm_answer == REFUSAL_STRING:
            return {
                "question": request.question,
                "answer": llm_answer,
                "citations": ""
            }
        
        # 4. Safely extract unique page numbers (handles flat AND nested keys without KeyError)
        pages = set()
        for chunk in relevant_chunks:
            # Check top-level key first
            p = chunk.get("page_number")
            
            # Fallback to nested dictionary if present
            if p is None and isinstance(chunk.get("metadata"), dict):
                p = chunk["metadata"].get("page_number")
                
            pages.add(p if p is not None else 1)
            
        source_pages = sorted(list(pages))
        citations_str = f"Sources: Pages {', '.join(map(str, source_pages))}"

        return {
            "question": request.question,
            "answer": llm_answer,
            "citations": citations_str
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


    
@app.get("/documents")
async def get_documents():
    """
    Returns all distinct documents currently stored in the vector database.
    """
    try:
        documents = list_documents()
        return {"documents": documents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



app.mount("/", StaticFiles(directory="static" , html=True), name="static")
