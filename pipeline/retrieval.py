import sys
import os
import chromadb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from pipeline.query_embedding import load_embedding_model, generate_query_embedding

DB_PATH = config.DB_PATH
COLLECTION_NAME = config.COLLECTION_NAME
DEFAULT_TOP_K = 3


def connect_database():
    """Connect to the local ChromaDB database and return the collection."""
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def search_documents(collection, model, query, n_results=DEFAULT_TOP_K):
    """Search ChromaDB for the most relevant chunks. Lower distance = closer match."""
    if not query.strip():
        print("Error: Query is empty.")
        return None

    query_vector = generate_query_embedding(model, query)
    return collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )


def display_results(query, results):
    """Print retrieved chunks with their metadata and similarity distance."""
    if not results or not results["ids"][0]:
        print("No results found.")
        return

    print(f"\nQuery: \"{query}\"")
    print("-" * 60)
    for rank, (chunk_id, doc, meta, dist) in enumerate(
        zip(results["ids"][0], results["documents"][0],
            results["metadatas"][0], results["distances"][0]), start=1
    ):
        print(f"Rank {rank}:")
        print(f"  Chunk ID  : {chunk_id}")
        print(f"  Title     : {meta.get('title', 'N/A')}")
        print(f"  Category  : {meta.get('category', 'N/A')}")
        print(f"  Distance  : {dist:.4f}")
        print(f"  Source    : {meta.get('source_url', 'N/A')}")
        print(f"  Text      : {doc}")
        print("-" * 60)


def main():
    # Load model and database once
    collection = connect_database()
    print("Loading embedding model...")
    model = load_embedding_model()

    # Single question from command line
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
        display_results(query, search_documents(collection, model, query))
        return

    # Interactive question loop
    print("Type your question or 'exit' to quit.")
    while True:
        try:
            query = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if query.lower() in ["exit", "quit", "q"]:
            break
        if query:
            display_results(query, search_documents(collection, model, query))


if __name__ == "__main__":
    main()
