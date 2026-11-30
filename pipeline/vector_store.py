import json
import os
import sys
import chromadb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config

DB_PATH = config.DB_PATH
COLLECTION_NAME = config.COLLECTION_NAME
EXPECTED_DIMENSIONS = config.EXPECTED_DIMENSIONS


def load_embeddings(file_path=None):
    """Read pre-computed embeddings and metadata from a JSONL file."""
    if file_path is None:
        file_path = config.EMBEDDINGS_PATH
    if not os.path.exists(file_path):
        print(f"Error: '{file_path}' not found. Run embedding.py first.")
        return []

    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def connect_database(db_path=DB_PATH):
    """Connect to a local ChromaDB database stored on disk."""
    return chromadb.PersistentClient(path=db_path)


def create_collection(client, collection_name=COLLECTION_NAME):
    """Create or retrieve a collection in ChromaDB."""
    return client.get_or_create_collection(name=collection_name)


def store_embeddings(collection, records):
    """Store embedding vectors, text, and metadata into ChromaDB using upsert."""
    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for record in records:
        vec = record.get("embedding", [])
        if len(vec) != EXPECTED_DIMENSIONS:
            continue

        ids.append(record.get("chunk_id"))
        embeddings.append(vec)
        documents.append(record.get("text", ""))
        metadatas.append({
            "doc_id": str(record.get("doc_id", "")),
            "title": str(record.get("title", "")),
            "category": str(record.get("category", "")),
            "owner": str(record.get("owner", "")),
            "source_url": str(record.get("source_url", "")),
            "published": str(record.get("published", "")),
            "version": str(record.get("version", ""))
        })

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )
    return len(ids)


def verify_storage(collection, expected_count):
    """Check stored count and print collection info and a sample record."""
    total_stored = collection.count()
    print(f"Collection: {collection.name}")
    print(f"Database: {DB_PATH}/")
    print(f"Stored records: {total_stored}")

    sample = collection.get(limit=1, include=["documents", "metadatas"])
    if sample and sample["ids"]:
        meta = sample["metadatas"][0]
        print(f"Sample ID: {sample['ids'][0]} | Title: {meta.get('title')} | Category: {meta.get('category')}")
        print(f"Sample Text: {sample['documents'][0][:90]}...")

    if total_stored == expected_count:
        print("Success: All records stored without duplicates.")


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else config.EMBEDDINGS_PATH

    # Step 1: Load embeddings
    records = load_embeddings(input_file)
    if not records:
        return

    # Step 2: Connect to local ChromaDB
    client = connect_database(DB_PATH)

    # Step 3: Get or create collection
    collection = create_collection(client, COLLECTION_NAME)

    # Step 4: Store records into ChromaDB
    stored = store_embeddings(collection, records)
    print(f"Saved {stored} records into ChromaDB.")

    # Step 5: Verify storage
    verify_storage(collection, expected_count=len(records))


if __name__ == "__main__":
    main()
