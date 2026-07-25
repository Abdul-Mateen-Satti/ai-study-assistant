from sentence_transformers import SentenceTransformer

# Load model locally
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Embed a single test sentence
text = "Linear algebra involves vector spaces and matrices."
vector = model.encode(text)

# Inspect dimension and sample values
print(f"Sentence: '{text}'")
print(f"Vector Dimension: {len(vector)}")
print(f"First 5 Float Coordinates: {vector[:5]}")