import sys
import os
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config

MODEL_NAME = config.EMBEDDING_MODEL_NAME
EXPECTED_DIMENSIONS = config.EXPECTED_DIMENSIONS
QUERY_INSTRUCTION = config.QUERY_INSTRUCTION


def load_embedding_model(model_name=MODEL_NAME):
    """Load the BGE-small embedding model."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def get_user_query():
    """Get the search question from command line or user input."""
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:]).strip()
    try:
        return input("Enter your question: ").strip()
    except EOFError:
        return "What is the monthly price of the Team plan?"


def generate_query_embedding(model, query):
    """Convert query text into a 384-dimensional vector with BGE instruction."""
    prefixed_query = QUERY_INSTRUCTION + query
    vector = model.encode(prefixed_query, normalize_embeddings=True)
    return vector.tolist()


def main():
    query = get_user_query()
    if not query:
        print("Error: No question provided.")
        return None

    print(f"Query: \"{query}\"")
    model = load_embedding_model()
    embedding = generate_query_embedding(model, query)

    print("Success: Query embedding generated.")
    print(f"Dimensions: {len(embedding)}")
    print(f"Sample values: {[round(x, 4) for x in embedding[:5]]}")
    return embedding


if __name__ == "__main__":
    main()
