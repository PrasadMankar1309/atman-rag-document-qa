from src.pdf_loader import find_pdfs, load_pdfs
from src.chunker import chunk_documents
from src.vector_store import get_chroma_store
from pathlib import Path
from dotenv import load_dotenv
import sys

load_dotenv(Path(__file__).resolve().parent / ".env")


def main(data_dir: str = "data"):
	pdfs = find_pdfs(data_dir)
	print(f"Found {len(pdfs)} PDF documents.")
	if not pdfs:
		print("No PDFs found in data/. Exiting.")
		return

	pages = load_pdfs(data_dir)
	print(f"Total pages: {len(pages)}")

	chunks = chunk_documents(pages)
	print(f"Total chunks: {len(chunks)}")

	# generate embeddings in batches to avoid memory spikes
	texts = [c["text"] for c in chunks]
	print("Generating embeddings...")
	from src.embeddings import embed_documents

	embeddings = embed_documents(texts)

	store = get_chroma_store()
	added = store.add_chunks(chunks, embeddings)

	print()
	print(f"Successfully indexed {added} new chunks into Chroma Cloud.")
	print(f"Collection: {store.collection_name}")


if __name__ == "__main__":
	data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
	main(data_dir)
