import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config

MODEL_NAME = config.EMBEDDING_MODEL_NAME
EXPECTED_DIMENSIONS = config.EXPECTED_DIMENSIONS


def load_chunks(file_path=None):
    """Read chunk dictionaries from a JSONL file."""
    if file_path is None:
        file_path = config.CHUNKS_PATH
    if not os.path.exists(file_path):
        print(f"Error: '{file_path}' not found. Run chunking.py first.")
        return []

    chunks = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def is_already_generated(output_path=None, expected_count=75):
    """Check if valid embeddings already exist to avoid unnecessary re-computation."""
    if output_path is None:
        output_path = config.EMBEDDINGS_PATH
    if not os.path.exists(output_path):
        return False

    try:
        with open(output_path, "r", encoding="utf-8") as f:
            valid_count = sum(1 for line in f if len(json.loads(line).get("embedding", [])) == EXPECTED_DIMENSIONS)
        return valid_count == expected_count
    except Exception:
        return False


def generate_embeddings(chunks, model_name=MODEL_NAME):
    """Convert chunk text into 384-dimensional numerical vectors using BGE-small."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Error: 'sentence-transformers' is not installed.")
        print("Install it with: pip install sentence-transformers")
        return []

    # Load model (from local cache first for speed, or download if needed)
    print(f"Loading embedding model: {model_name}...")
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)

    # Extract text from every chunk
    texts = [chunk.get("text", "") for chunk in chunks]

    # Convert text strings into normalized 384-dimensional vectors
    print(f"Generating embeddings for {len(texts)} chunks...")
    vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    # Attach embedding vector to each chunk while preserving all original metadata
    records = []
    for chunk, vector in zip(chunks, vectors):
        record = dict(chunk)
        record["embedding"] = vector.tolist()
        records.append(record)

    return records


def save_embeddings(records, output_path=None):
    """Save records with embeddings to a JSONL file."""
    if output_path is None:
        output_path = config.EMBEDDINGS_PATH
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    input_file = config.CHUNKS_PATH
    output_file = config.EMBEDDINGS_PATH
    force = "--force" in sys.argv

    # Step 1: Load chunks
    chunks = load_chunks(input_file)
    if not chunks:
        return

    # Step 2: Skip if already generated (unless --force is passed)
    if not force and is_already_generated(output_file, len(chunks)):
        print(f"Embeddings already exist in '{output_file}' ({len(chunks)} chunks).")
        print("Use 'python embedding.py --force' to regenerate.")
        return

    # Step 3: Generate embeddings
    records = generate_embeddings(chunks, model_name=MODEL_NAME)
    if not records:
        return

    # Step 4: Save to file
    save_embeddings(records, output_file)

    # Step 5: Print summary
    print(f"Total chunks processed: {len(chunks)}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Embedding dimensions: {len(records[0]['embedding'])}")
    print(f"Embeddings generated: {len(records)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
