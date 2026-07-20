import os
import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException, status

app = FastAPI()

# 1. Where the path comes from:
# Currently using pathlib to find the root directory automatically relative to this file.
# In the future, this string configuration should be moved to app/core/config.py
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data"

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB converted to Bytes

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/upload")
async def upload_pdf(file: UploadFile):
    # Validation A: Check File Extension / Content Type
    if not file.filename.lower().endswith(".pdf"):
        # HTTP 415 is explicitly for "Unsupported Media Type"
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Invalid file type. Only PDF files are allowed."
        )

    # Validation B: Smart File Size Check (Answers Question 1)
    # We move the stream cursor to the end (0 bytes from position 2, the end) to find the size
    await file.seek(0, 2)
    file_size = await file.tell()
    await file.seek(0)  # CRITICAL: Reset cursor back to start so we can read it later

    if file_size > MAX_FILE_SIZE:
        # HTTP 413 is explicitly for "Payload Too Large"
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File is too large. Maximum allowed size is 5MB."
        )

    # Unique Filename Strategy: Prepending a UUIDv4 prevents identical names from colliding
    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    destination_path = UPLOAD_DIR / unique_filename

    # Ensure the target directory exists on disk
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Safe Writing & Error Cleanup (Answers Question 3)
    try:
        with open(destination_path, "wb") as buffer:
            # Streaming the file chunks keeps memory footprints low
            while chunk := await file.read(64 * 1024):  # Read in 64KB pieces
                buffer.write(chunk)
    except Exception as e:
        # If writing fails midway, delete the partial/corrupt file immediately
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while saving the file: {str(e)}"
        )

    # Return success payload
    size_in_kb = round(file_size / 1024, 2)
    return {
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_kb": size_in_kb,
        "status": "uploaded successfully"
    }