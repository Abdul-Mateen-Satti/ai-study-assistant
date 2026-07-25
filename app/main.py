import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException, status

from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import chunk_text
from app.services.embedding_service import generate_embeddings, get_embedding_model


# 1. Define Modern FastAPI Lifespan Context Manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    # RUNS ON STARTUP: Pre-load the embedding model into RAM
    print("\n[STARTUP] Loading SentenceTransformer model into RAM...")
    get_embedding_model()
    print("[STARTUP] Model loaded and ready! App is accepting requests.\n")
    
    yield  # Application receives requests here
    
    # RUNS ON SHUTDOWN (Optional cleanup)
    print("\n[SHUTDOWN] Cleaning up resources...")


# 2. Pass lifespan to FastAPI initialization
app = FastAPI(lifespan=lifespan)

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data"
MAX_FILE_SIZE = 3 * 1024 * 1024  # 3MB limit


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Invalid file type. Only PDF files are allowed.",
        )

    if file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File is too large. Maximum allowed size is {MAX_FILE_SIZE / (1024 * 1024)}MB.",
        )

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
            chunk_size=1000,
            overlap=200,
        )

        # Step 4: Generate 384-dim embeddings (Model is already warm in RAM!)
        enriched_chunks = generate_embeddings(chunks)

    except HTTPException:
        if destination_path.exists():
            destination_path.unlink()
        raise

    except Exception as e:
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))

    size_in_kb = round(file.size / 1024, 2)
    vector_dim = len(enriched_chunks[0]["embedding"]) if enriched_chunks else 0

    clean_chunks_for_response = [
        {
            "id": c["id"],
            "page_number": c["page_number"],
            "chunk_index": c["chunk_index"],
            "text": c["text"],
            "has_embedding": "embedding" in c,
        }
        for c in enriched_chunks
    ]

    return {
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_kb": size_in_kb,
        "total_pages": len(parsed_pages),
        "total_chunks": len(enriched_chunks),
        "vector_dimension": vector_dim,
        "chunks": clean_chunks_for_response,
        "status": "uploaded, parsed, chunked, and embedded successfully",
    }