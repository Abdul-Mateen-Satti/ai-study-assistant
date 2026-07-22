from pathlib import Path
from typing import List, Dict, Any
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from fastapi import HTTPException, status

def extract_text_from_pdf(file_path: Path) -> List[Dict[str, Any]]:
    try:
        reader = PdfReader(file_path)
        
        # Error Check: Stop encrypted or password-protected files
        if reader.is_encrypted:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Protected file. PDF is encrypted or password-protected."
            )
        
        extracted_pages = []
        
        # Loop through pages individually to preserve page-level tracking
        for index, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            
            extracted_pages.append({
                "page_number": index + 1,
                "text": page_text.strip()
            })
            
        return extracted_pages

    except PdfReadError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted file structure. Unable to parse PDF contents."
        )
    except HTTPException:
        raise  # Re-raise our intentional HTTP exceptions
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected extraction failure: {str(e)}"
        )