import sys
import os
import chromadb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from pipeline.query_embedding import load_embedding_model, generate_query_embedding

DB_PATH = config.DB_PATH
COLLECTION_NAME = config.COLLECTION_NAME
TOP_K = 3


def connect_database():
    """Connect to ChromaDB and return the collection, initializing it if empty."""
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # Auto-initialize on fresh cloud deployment if database has not been built yet
    if collection.count() == 0 and os.path.exists(config.EMBEDDINGS_PATH):
        from pipeline.vector_store import load_embeddings, store_embeddings
        records = load_embeddings(config.EMBEDDINGS_PATH)
        if records:
            store_embeddings(collection, records)

    return collection


def retrieve_chunks(collection, model, query):
    """Search ChromaDB and return the top matching chunks."""
    query_vector = generate_query_embedding(model, query)
    return collection.query(
        query_embeddings=[query_vector],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"]
    )


def build_context(results):
    """Format retrieved chunks into a readable block for the prompt."""
    chunks = []
    for text, meta in zip(
        results["documents"][0],
        results["metadatas"][0]
    ):
        chunks.append(
            f"Document: {meta.get('title', 'Unknown')} (Date: {meta.get('published', 'Unknown date')})\n"
            f"Content: {text}"
        )
    return "\n\n---\n\n".join(chunks)


def build_prompt(query, context):
    """Combine the user question and retrieved context into the final prompt."""
    return f"""You are Asterline AI Assistant, an enterprise knowledge-base assistant dedicated exclusively to Asterline Labs documentation.

STRICT INSTRUCTIONS:
1. GREETINGS: If the user only sends a greeting or casual salutation (e.g., "hi", "hii", "hello", "hey", "heyy", "hey there", "hi there", "yo", "sup", "what's up", "whats up", "howdy", "greetings", "good morning", "good afternoon", "good evening", "good night", "hola", "namaste", "how are you", "how's it going", "hows it going"), respond warmly and invite questions about Asterline:
   "Hello! I am the Asterline AI Assistant. I can answer questions about Asterline Labs documentation, including products, incidents, pricing, architecture, and policies. How can I help you today?"
2. OUT-OF-SCOPE / UNRELATED QUESTIONS: If the user asks about anything not covered in the Asterline Labs documentation (such as general knowledge, other companies, chit-chat, or topics absent from the documents), strictly respond:
   "I can only answer questions related to Asterline Labs documentation. This topic is not covered in the knowledge base."
3. IN-SCOPE QUESTIONS: Answer accurately, concisely, and factually using ONLY the provided DOCUMENT CONTEXT below. Do not assume or extrapolate.
4. CONFLICTS: If documents conflict, the more recent one takes priority. State the updated policy naturally.
5. CLEAN CONVERSATIONAL OUTPUT: Provide ONLY the direct conversational answer. Never include bullet points for chunk IDs, document titles, notes, or source references.

USER QUESTION:
{query}

DOCUMENT CONTEXT:
{context}

ANSWER:"""


def display_prompt(prompt):
    """Print the full augmented prompt to the terminal."""
    print("\n" + "=" * 60)
    print("AUGMENTED PROMPT (will be sent to the AI model)")
    print("=" * 60)
    print(prompt)
    print("=" * 60)


def main():
    print("Loading embedding model...")
    model = load_embedding_model()
    collection = connect_database()

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:]).strip()
    else:
        try:
            query = input("Enter your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return

    if not query:
        print("Error: Empty question.")
        return

    results = retrieve_chunks(collection, model, query)

    if not results or not results["ids"][0]:
        print("No relevant chunks found.")
        return

    prompt = build_prompt(query, build_context(results))
    display_prompt(prompt)
    print("\nPrompt is ready for the next stage (LLM Answer Generation).")


if __name__ == "__main__":
    main()
