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
    # Validation A: Extension check (unchanged)
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Invalid file type. Only PDF files are allowed."
        )

    safe_original_name = Path(file.filename).name
    extension = Path(safe_original_name).suffix.lower()
    unique_filename = f"{uuid.uuid4()}{extension}"
    destination_path = UPLOAD_DIR / unique_filename
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    total_size = 0
    try:
        with open(destination_path, "wb") as buffer:
            while chunk := await file.read(64 * 1024):
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE:
                    buffer.close()
                    destination_path.unlink()  # delete the partial file
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="File is too large. Maximum allowed size is 5MB."
                    )
                buffer.write(chunk)
    except HTTPException:
        raise  # re-raise our own validation errors as-is, don't treat them as write failures
    except Exception as e:
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while saving the file: {str(e)}"
        )

    size_in_kb = round(total_size / 1024, 2)
    return {
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_kb": size_in_kb,
        "status": "uploaded successfully"
    }