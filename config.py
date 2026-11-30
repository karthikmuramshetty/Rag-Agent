import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, "data")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.jsonl")
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.jsonl")

# ChromaDB vector store
DB_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "asterline_documents"

# Embedding model settings
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EXPECTED_DIMENSIONS = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Gemini generation models (primary and fallback)
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash"]
