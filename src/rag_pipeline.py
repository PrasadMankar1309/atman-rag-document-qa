import os
from typing import Dict, Any, List
from .retriever import Retriever
from .llm import generate_answer

# Configuration
TOP_K = 5
# Chroma's default squared-L2 distance is used by the collection. On this corpus,
# supported questions are below about 1.3 while unrelated questions are above 1.6.
RELEVANCE_THRESHOLD = 1.4
FALLBACK_ANSWER = "I couldn't find this information in the provided documents."


def answer_question(question: str) -> Dict[str, Any]:
	question = (question or "").strip()
	if not question:
		return {"answer": "", "sources": [], "error": "Empty question"}

	retriever = Retriever(top_k=TOP_K)
	results = retriever.retrieve(question)

	if not results:
		return {"answer": FALLBACK_ANSWER, "sources": []}

	# simple relevance check: inspect best distance
	best = results[0]
	try:
		best_dist = float(best.get("distance", 1.0))
	except Exception:
		best_dist = 1.0

	if best_dist > RELEVANCE_THRESHOLD:
		return {"answer": FALLBACK_ANSWER, "sources": []}

	# Build context from top results
	context_parts: List[str] = []
	sources = []
	for r in results:
		txt = r.get("text", "")
		if not txt:
			continue
		header = f"Source: {r.get('document')} | Page: {r.get('page')} | Chunk: {r.get('chunk_id')}"
		context_parts.append(header + "\n" + txt)
		sources.append({"document": r.get("document"), "page": r.get("page"), "chunk_id": r.get("chunk_id")})

	context = "\n\n---\n\n".join(context_parts)
	if os.getenv("DEBUG_RAG") == "1":
		print("=============================\nUSER QUESTION\n=============================\n")
		print(question)
		print("\n=============================\nRETRIEVED RESULTS\n=============================\n")
		for result in results:
			print({key: result.get(key) for key in ("document", "page", "chunk_id", "distance")})
			print(result.get("text", ""))
		print("\n=============================\nRETRIEVED CONTEXT\n=============================\n")
		print(context)
		print("\n=============================\nEND CONTEXT\n=============================\n")

	answer_text = generate_answer(context=context, question=question)
	# Do not present nearest-neighbor passages as citations when the model
	# correctly determines that they do not answer the question.
	if FALLBACK_ANSWER.lower() in answer_text.lower():
		return {"answer": FALLBACK_ANSWER, "sources": []}

	return {"answer": answer_text, "sources": sources}


if __name__ == "__main__":
	q = "What is the SLA for uptime?"
	out = answer_question(q)
	print(out)

