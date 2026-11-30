def get_user_query():
    """Ask the user for a question and return it."""
    while True:
        query = input("Enter your question (or 'exit' to quit): ").strip()

        if query.lower() == "exit":
            print("Exiting. Goodbye!")
            return None

        if not query:
            # Empty input — ask again
            print("Please enter a valid question. It cannot be empty.")
            continue

        return query


def main():
    """Run the User Query stage."""
    print("=== User Query Stage ===")

    query = get_user_query()

    if query:
        print(f"\nYou entered: \"{query}\"")
        print("Query is ready for the next stage (Query Embedding).")


if __name__ == "__main__":
    main()
