from typing import List, Dict, Any


def chunk_text(
    pages: List[Dict[str, Any]],
    filename: str,
    original_filename: str,          # NEW
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[Dict[str, Any]]:
    if overlap >= chunk_size:
        raise ValueError("Overlap must be strictly smaller than chunk_size.")

    chunks: List[Dict[str, Any]] = []

    for page in pages:
        page_number = page.get("page_number")
        text = page.get("text", "").strip()
        if not text:
            continue

        text_length = len(text)
        start = 0
        chunk_idx = 0

        while start < text_length:
            end = min(start + chunk_size, text_length)

            if end < text_length:
                boundary = text.rfind(" ", start, end)
                if boundary != -1 and boundary > start:
                    end = boundary

            chunk_str = text[start:end].strip()

            chunks.append({
                "id": f"{filename}_p{page_number}_c{chunk_idx}",
                "filename": filename,
                "original_filename": original_filename,   # NEW
                "page_number": page_number,
                "chunk_index": chunk_idx,
                "text": chunk_str,
            })
            chunk_idx += 1

            if end >= text_length:
                break

            next_start = end - overlap
            start = next_start if next_start > start else end

    return chunks