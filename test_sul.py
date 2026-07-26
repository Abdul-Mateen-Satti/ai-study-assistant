import chromadb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_DIR = BASE_DIR / "data" / "chroma"
COLLECTION_NAME = "study_assistant_docs"

client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))

# --- Uncomment this block ONCE to wipe old test data, then comment it back out ---
# try:
#     client.delete_collection(name=COLLECTION_NAME)
#     print(f"🗑️  Deleted existing collection '{COLLECTION_NAME}'")
# except Exception:
#     print("No existing collection to delete.")
# ---------------------------------------------------------------------------------

try:
    collection = client.get_collection(name=COLLECTION_NAME)
    total_chunks = collection.count()
    print(f"\n✅ Found collection '{COLLECTION_NAME}'")
    print(f"📊 Total chunks in database: {total_chunks}")

    if total_chunks > 0:
        sample = collection.get(limit=1, include=["documents", "metadatas"])
        print(f"ID:       {sample['ids'][0]}")
        print(f"Metadata: {sample['metadatas'][0]}")
        print(f"Text:     {sample['documents'][0][:150]}...")

except ValueError:
    print(f"\n❌ Collection '{COLLECTION_NAME}' does not exist yet — upload a PDF first.")