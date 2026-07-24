import os
import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException, status
from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import chunk_text

app = FastAPI()

# 1. Where the path comes from:
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data"

MAX_FILE_SIZE = 3 * 1024 * 1024  # 3MB converted to Bytes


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

    # Validation B: Size check BEFORE processing starts!
    if file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File is too large. Maximum allowed size is {MAX_FILE_SIZE / (1024 * 1024)}MB.",
        )

    # Safe to proceed: Generate filenames and paths
    safe_original_name = Path(file.filename).name
    extension = Path(safe_original_name).suffix.lower()
    unique_filename = f"{uuid.uuid4()}{extension}"
    destination_path = UPLOAD_DIR / unique_filename
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with open(destination_path, "wb") as buffer:
            while chunk := await file.read(64 * 1024):
                buffer.write(chunk)
        
        # Extract pages and chunk text
# Extract pages and chunk text
        parsed_pages = extract_text_from_pdf(destination_path)
        chunks = chunk_text(parsed_pages, filename=unique_filename, chunk_size=1000, overlap=200)

    except HTTPException:
        if destination_path.exists():
            destination_path.unlink()
        raise  # preserve the original status code and message

    except Exception as e:
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))

    size_in_kb = round(file.size / 1024, 2)
    return {
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_kb": size_in_kb,
        "total_pages": len(parsed_pages),
        "total_chunks": len(chunks),
        "chunks": chunks,
        "status": "uploaded, parsed, and chunked successfully",
    }