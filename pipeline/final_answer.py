import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.prompt_augmentation import (
    connect_database,
    retrieve_chunks,
    build_context,
    build_prompt,
    load_embedding_model,
)
from pipeline.llm_generation import load_api_key, call_gemini


def display_final_answer(query, answer, results=None):
    """Display the final answer with question and sources."""
    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(f"Question : {query}")
    print("-" * 60)

    if not answer:
        print("Error: Could not generate an answer.")
        print("=" * 60)
        return

    print("Answer:")
    print(answer.strip())

    # Print supporting sources if available
    if results and results.get("ids") and results["ids"][0]:
        print("-" * 60)
        print("Sources:")
        for idx, (chunk_id, meta) in enumerate(
            zip(results["ids"][0], results["metadatas"][0]), start=1
        ):
            title = meta.get("title", "Unknown")
            print(f"  {idx}. [{chunk_id}] {title}")

    print("=" * 60)


def main():
    api_key = load_api_key()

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
    print("Generating answer with Gemini...")
    answer = call_gemini(prompt, api_key)

    display_final_answer(query, answer, results)


if __name__ == "__main__":
    main()
