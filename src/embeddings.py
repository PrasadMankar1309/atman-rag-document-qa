from typing import Any, List

_MODEL: Any = None


def _get_model() -> Any:
	global _MODEL
	if _MODEL is None:
		from sentence_transformers import SentenceTransformer

		_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
	return _MODEL


def embed_documents(texts: List[str]) -> List[List[float]]:
	model = _get_model()
	emb = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
	# ensure list of lists
	return [e.tolist() for e in emb]


def embed_query(text: str) -> List[float]:
	model = _get_model()
	emb = model.encode([text], show_progress_bar=False, convert_to_numpy=True)
	return emb[0].tolist()


if __name__ == "__main__":
	print("Loading model and encoding a test sentence...")
	v = embed_query("Hello world")
	print(len(v))
