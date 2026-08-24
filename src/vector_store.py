import os
from pathlib import Path
from typing import List, Dict
import chromadb
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class ChromaStore:
	def __init__(self, collection_name: str = "rag_documents"):
		api_key = os.getenv("CHROMA_API_KEY")
		tenant = os.getenv("CHROMA_TENANT")
		database = os.getenv("CHROMA_DATABASE")
		cloud_host = os.getenv("CHROMA_HOST", "api.trychroma.com")
		missing = [name for name, value in {
			"CHROMA_API_KEY": api_key,
			"CHROMA_TENANT": tenant,
			"CHROMA_DATABASE": database,
		}.items() if not value]
		if missing:
			raise EnvironmentError(f"Missing Chroma environment variables: {', '.join(missing)}")

		try:
			self.client = chromadb.CloudClient(
				api_key=api_key,
				tenant=tenant,
				database=database,
				cloud_host=cloud_host,
			)
		except Exception as exc:
			if "permission denied" in str(exc).lower():
				raise PermissionError(
					"Chroma Cloud denied access. Verify that CHROMA_API_KEY belongs to "
					f"tenant '{tenant}' and database '{database}'."
				) from exc
			raise RuntimeError(f"Could not connect to Chroma Cloud: {exc}") from exc
		self.collection_name = collection_name
		self.collection = self.client.get_or_create_collection(name=self.collection_name)

	def get_collection(self):
		return self.collection

	def add_chunks(self, chunks: List[Dict], embeddings: List[List[float]]):
		"""Add chunks into Chroma collection. Avoids duplicates by ID."""
		if not chunks:
			return 0

		ids = [c["chunk_id"] for c in chunks]
		documents = [c["text"] for c in chunks]
		metadatas = [{"document": c["document"], "page": c["page"], "chunk_id": c["chunk_id"]} for c in chunks]

		# check existing ids
		existing_ids = set()
		try:
			existing = self.collection.get() or {}
			existing_ids = set(existing.get("ids", []))
		except Exception:
			existing_ids = set()

		to_add_ids = []
		to_add_docs = []
		to_add_embs = []
		to_add_meta = []
		for _id, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
			if _id in existing_ids:
				continue
			to_add_ids.append(_id)
			to_add_docs.append(doc)
			to_add_embs.append(emb)
			to_add_meta.append(meta)

		if not to_add_ids:
			return 0

		self.collection.add(ids=to_add_ids, documents=to_add_docs, metadatas=to_add_meta, embeddings=to_add_embs)
		return len(to_add_ids)

	def query(self, query_embedding: List[float], top_k: int = 5) -> Dict:
		"""Query the collection, returning dict of results including distances and metadata."""
		res = self.collection.query(query_embeddings=[query_embedding], n_results=top_k, include=["documents", "metadatas", "distances"])
		return res

	def count(self) -> int:
		try:
			info = self.collection.count()
			return int(info)
		except Exception:
			try:
				results = self.collection.get() or {}
				return len(results.get("ids", []))
			except Exception:
				return 0


def get_chroma_store() -> ChromaStore:
	return ChromaStore()


if __name__ == "__main__":
	store = get_chroma_store()
	print("Collection:", store.collection_name)

