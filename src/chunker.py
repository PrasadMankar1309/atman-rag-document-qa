from typing import List, Dict


def _words(text: str) -> List[str]:
	return text.split()


def chunk_documents(pages: List[Dict], chunk_size: int = 800, overlap: int = 150) -> List[Dict]:
	"""Chunk page records into deterministic chunks.

	pages: list of {document, page, text}
	returns list of {chunk_id, document, page, text}
	"""
	chunks: List[Dict] = []
	for page in pages:
		doc = page.get("document")
		page_no = page.get("page")
		text = page.get("text") or ""

		if not text.strip():
			continue

		# Split into paragraphs to avoid mid-paragraph cuts
		paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]

		buffer_words: List[str] = []
		chunk_index = 0

		def flush_chunk(buf_words):
			nonlocal chunk_index
			if not buf_words:
				return None
			chunk_text = " ".join(buf_words).strip()
			document_stem = doc.rsplit(".", 1)[0].replace(" ", "_")
			chunk_id = f"{document_stem}_{str(page_no).zfill(3)}_{str(chunk_index + 1).zfill(3)}"
			chunk_index += 1
			return {
				"chunk_id": chunk_id,
				"document": doc,
				"page": page_no,
				"text": chunk_text,
			}

		for para in paragraphs:
			p_words = _words(para)
			if len(buffer_words) + len(p_words) <= chunk_size:
				buffer_words.extend(p_words)
			else:
				# flush current buffer
				c = flush_chunk(buffer_words)
				if c:
					chunks.append(c)

				# start new buffer with overlap
				if overlap > 0:
					buffer_words = buffer_words[-overlap:]
				else:
					buffer_words = []

				# if paragraph itself larger than chunk_size, split the paragraph
				if len(p_words) > chunk_size:
					start = 0
					while start < len(p_words):
						end = start + chunk_size
						part = p_words[start:end]
						c = flush_chunk(part)
						if c:
							chunks.append(c)
						start = end - overlap if overlap < len(part) else end
					buffer_words = []
				else:
					buffer_words.extend(p_words)

		# final flush
		c = flush_chunk(buffer_words)
		if c:
			chunks.append(c)

	return chunks


if __name__ == "__main__":
	# simple test
	pages = [{"document": "test.pdf", "page": 1, "text": "".join(["word "]*1000)}]
	ch = chunk_documents(pages)
	print(f"Created {len(ch)} chunks")

