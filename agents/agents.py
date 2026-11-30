import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.prompt_augmentation import (
    connect_database,
    retrieve_chunks,
    build_context,
    build_prompt,
)
from pipeline.llm_generation import call_gemini


def research_agent(collection, embed_model, query):
    """Retrieve the top matching document chunks for the query."""
    results = retrieve_chunks(collection, embed_model, query)

    if not results or not results["ids"][0]:
        return None, "No relevant document chunks were found.", []

    chunks_found = []
    for chunk_id, meta, dist in zip(
        results["ids"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks_found.append({
            "chunk_id": chunk_id,
            "title": meta.get("title", "Unknown"),
            "category": meta.get("category", "Unknown"),
            "published": meta.get("published", "Unknown"),
            "distance": round(dist, 4),
        })

    summary = f"Found {len(chunks_found)} relevant chunk(s)."
    return results, summary, chunks_found


def verification_agent(results):
    """Check chunks for date conflicts and cross-category mixing."""
    if not results or not results["ids"][0]:
        return "Verification skipped: no chunks to verify."

    metas = results["metadatas"][0]
    ids = results["ids"][0]
    notes = []

    # Collect and sort chunks by published date
    dates = [
        (meta.get("published", ""), chunk_id, meta.get("title", "Unknown"))
        for chunk_id, meta in zip(ids, metas)
        if meta.get("published", "")
    ]

    if len(dates) > 1:
        dates.sort(reverse=True)
        newest = dates[0]
        notes.append(f"Most recent chunk: [{newest[1]}] '{newest[2]}' (published: {newest[0]}).")
        notes.append("Multiple chunks found. If they conflict, the most recent takes priority.")
    elif len(dates) == 1:
        notes.append(f"Single dated chunk: [{dates[0][1]}] published {dates[0][0]}.")
    else:
        notes.append("No published dates found in retrieved chunks.")

    # Flag if chunks span more than one category
    categories = set(m.get("category", "") for m in metas)
    if len(categories) > 1:
        notes.append(
            f"Chunks span multiple categories: {', '.join(c for c in categories if c)}. "
            "Consider whether all are relevant."
        )

    return " | ".join(notes)


def answer_agent(query, results, api_key):
    """Build the augmented prompt and generate the final answer using Gemini."""
    prompt = build_prompt(query, build_context(results))
    return call_gemini(prompt, api_key)


def run_agents(collection, embed_model, api_key, query):
    """Run all three agents in sequence and return their combined results."""
    output = {
        "research_summary": "",
        "research_chunks": [],
        "verification_notes": "",
        "answer": "",
        "sources": [],
        "error": "",
    }

    # Agent 1: Research
    research_result = research_agent(collection, embed_model, query)
    if research_result[0] is None:
        output["error"] = research_result[1]
        return output

    results, summary, chunks_found = research_result
    output["research_summary"] = summary
    output["research_chunks"] = chunks_found
    output["sources"] = [
        {"chunk_id": c["chunk_id"], "title": c["title"]} for c in chunks_found
    ]

    # Agent 2: Verification
    output["verification_notes"] = verification_agent(results)

    # Agent 3: Answer
    answer_res = answer_agent(query, results, api_key)
    if isinstance(answer_res, tuple):
        answer, err_msg = answer_res
    else:
        answer, err_msg = answer_res, None

    if answer:
        output["answer"] = answer
    else:
        output["error"] = err_msg or "Gemini did not return an answer. Please check your API key and connection."

    return output
