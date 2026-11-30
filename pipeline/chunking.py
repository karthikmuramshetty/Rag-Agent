import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config


def load_jsonl(file_path):
    """Read a JSONL file line by line into a list of dictionaries."""
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return []

    records = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        print(f"Error reading '{file_path}': {e}")
        return []

    return records


def is_already_chunked(records):
    """Check if the dataset is already split into chunks."""
    return bool(records and "chunk_id" in records[0])


def split_text_into_chunks(text, chunk_size=50, overlap=10):
    """
    Split text into overlapping word chunks.
    chunk_size: number of words per chunk.
    overlap: shared words between chunks to preserve context.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_full_documents(documents, chunk_size=50, overlap=10):
    """Split full documents into chunks while keeping all metadata."""
    chunks = []
    for doc in documents:
        doc_id = doc.get("doc_id", "doc")
        text = doc.get("text") or doc.get("content") or ""
        pieces = split_text_into_chunks(text, chunk_size, overlap)

        for index, piece in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{doc_id}:{index}",
                "doc_id": doc_id,
                "title": doc.get("title", ""),
                "category": doc.get("category", ""),
                "owner": doc.get("owner", ""),
                "source_url": doc.get("source_url", ""),
                "published": doc.get("published", ""),
                "version": doc.get("version", ""),
                "text": piece
            })
    return chunks


def save_chunks_to_jsonl(chunks, output_path):
    """Save chunk dictionaries to a JSONL file."""
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main():
    # Use default files or command-line arguments if provided
    input_file = sys.argv[1] if len(sys.argv) > 1 else config.CORPUS_PATH
    output_file = sys.argv[2] if len(sys.argv) > 2 else config.CHUNKS_PATH

    # Step 1: Load documents
    records = load_jsonl(input_file)
    if not records:
        print(f"No records found in '{input_file}'.")
        return

    # Step 2: Check if data is already chunked (like corpus.jsonl) or needs chunking
    if is_already_chunked(records):
        print("Dataset is already pre-chunked. Preserving original chunks.")
        final_chunks = records
    else:
        print("Full documents detected. Splitting into chunks...")
        final_chunks = chunk_full_documents(records, chunk_size=50, overlap=10)

    # Step 3: Save final chunks
    save_chunks_to_jsonl(final_chunks, output_file)

    # Step 4: Print summary counts
    unique_docs = len(set(c.get("doc_id") for c in final_chunks if "doc_id" in c))
    print(f"Total documents: {unique_docs}")
    print(f"Total chunks created: {len(final_chunks)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
