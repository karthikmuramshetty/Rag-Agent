import sys
import os
import time
from dotenv import load_dotenv
from google import genai

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from pipeline.prompt_augmentation import (
    connect_database,
    retrieve_chunks,
    build_context,
    build_prompt,
    load_embedding_model,
)

GEMINI_MODELS = config.GEMINI_MODELS


def load_api_key():
    """Read the Gemini API key from the .env file."""
    load_dotenv(override=True)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("Error: GEMINI_API_KEY not found.")
        print("Add it to your .env file: GEMINI_API_KEY=your_key_here")
        sys.exit(1)
    return key


def call_gemini(prompt, api_key):
    """Send the augmented prompt to Gemini and return (answer_text, error_message)."""
    if not api_key:
        return None, "GEMINI_API_KEY is empty. Please set it in your .env or Streamlit Cloud Secrets."

    api_key = api_key.strip("'\" \r\n\t")
    key_diag = f"length={len(api_key)}, start='{api_key[:6]}...', end='...{api_key[-4:]}'"
    client = genai.Client(api_key=api_key)
    last_error = ""

    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                if response and response.text:
                    return response.text, None
            except Exception as e:
                err_type = type(e).__name__
                last_error = f"{err_type}: {e}"
                print(f"Notice: {model_name} attempt {attempt + 1} failed ({err_type}: {e})")
                time.sleep(1)
                continue

    return None, f"Gemini API error [Key info: {key_diag}] ({last_error})"


def display_answer(query, answer):
    """Print the question and the generated answer."""
    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)
    print(f"Question : {query}")
    print("-" * 60)
    print(answer)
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
    print(f"Sending prompt to {GEMINI_MODELS[0]}...")

    res = call_gemini(prompt, api_key)
    answer = res[0] if isinstance(res, tuple) else res
    if answer:
        display_answer(query, answer)
    else:
        err = res[1] if isinstance(res, tuple) else "Unknown error"
        print(f"Error: {err}")


if __name__ == "__main__":
    main()
