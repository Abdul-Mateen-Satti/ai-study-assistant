"""
ChromaDB Inspection Tool
-------------------------
A standing dev utility for inspecting the project's vector database.
Run this any time you want to see what's actually stored, without needing
the running FastAPI server.

Usage:
    python inspect_db.py                  # summary + sample
    python inspect_db.py --wipe           # deletes the collection (asks for confirmation)
    python inspect_db.py --full           # lists every distinct document stored

IMPORTANT: Stop your uvicorn server before running this. Two processes
holding the same ChromaDB file at once can produce inconsistent reads.
"""

import argparse
import chromadb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_DIR = BASE_DIR / "data" / "chroma"
COLLECTION_NAME = "study_assistant_docs"


def get_collection(client):
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except ValueError:
        print(f"❌ Collection '{COLLECTION_NAME}' does not exist yet — upload a PDF first.")
        return None


def wipe_collection(client):
    confirm = input(
        f"⚠️  This will permanently delete ALL data in '{COLLECTION_NAME}'. Type 'yes' to confirm: "
    )
    if confirm.strip().lower() != "yes":
        print("Aborted. Nothing was deleted.")
        return
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"🗑️  Deleted collection '{COLLECTION_NAME}'.")
    except Exception:
        print("No existing collection to delete.")


def print_summary(collection):
    total = collection.count()
    print(f"\n✅ Found collection '{COLLECTION_NAME}'")
    print(f"📊 Total chunks in database: {total}")

    if total == 0:
        return

    sample = collection.get(limit=1, include=["documents", "metadatas"])
    print("\n--- Sample chunk ---")
    print(f"ID:       {sample['ids'][0]}")
    print(f"Metadata: {sample['metadatas'][0]}")
    print(f"Text:     {sample['documents'][0][:150]}...")


def print_full_document_list(collection):
    total = collection.count()
    if total == 0:
        print("No chunks stored.")
        return

    all_data = collection.get(include=["metadatas"])

    # Dedupe by filename -> keep one representative metadata entry per document
    seen = {}
    for meta in all_data["metadatas"]:
        fname = meta.get("filename", "UNKNOWN")
        if fname not in seen:
            seen[fname] = meta

    print(f"\n📚 Distinct documents in collection: {len(seen)}")
    for fname, meta in seen.items():
        original = meta.get("original_filename", "unknown")
        print(f"  - {original}  (stored as: {fname})")


def main():
    parser = argparse.ArgumentParser(description="Inspect the project's ChromaDB collection.")
    parser.add_argument("--wipe", action="store_true", help="Delete the entire collection (asks for confirmation).")
    parser.add_argument("--full", action="store_true", help="List every distinct document stored.")
    args = parser.parse_args()

    print(f"Looking for ChromaDB at: {CHROMA_DB_DIR}")
    if not CHROMA_DB_DIR.exists():
        print("❌ This path does not exist. Have you uploaded any PDFs yet?")
        return

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))

    if args.wipe:
        wipe_collection(client)
        return

    collection = get_collection(client)
    if collection is None:
        return

    print_summary(collection)

    if args.full:
        print_full_document_list(collection)


if __name__ == "__main__":
    main()