from typing import List, Dict
from .embeddings import embed_query
from .vector_store import get_chroma_store


class Retriever:
	def __init__(self, top_k: int = 5):
		self.store = get_chroma_store()
		self.top_k = top_k

	def retrieve(self, question: str) -> List[Dict]:
		q_emb = embed_query(question)
		res = self.store.query(q_emb, top_k=self.top_k)

		results = []
		# Res format from chroma: dict with 'ids','documents','metadatas','distances'
		ids = res.get("ids", [[]])[0]
		docs = res.get("documents", [[]])[0]
		metas = res.get("metadatas", [[]])[0]
		dists = res.get("distances", [[]])[0]

		for _id, doc, meta, dist in zip(ids, docs, metas, dists):
			results.append({
				"text": doc,
				"document": meta.get("document"),
				"page": meta.get("page"),
				"chunk_id": meta.get("chunk_id"),
				"distance": dist,
			})

		return results


if __name__ == "__main__":
	r = Retriever()
	print(r.retrieve("What is the support contact?"))

