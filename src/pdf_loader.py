import os
from typing import List, Dict
import fitz  # PyMuPDF


def find_pdfs(data_dir: str = "data") -> List[str]:
	files = []
	if not os.path.isdir(data_dir):
		return files
	for entry in os.listdir(data_dir):
		if entry.lower().endswith(".pdf"):
			files.append(os.path.join(data_dir, entry))
	return sorted(files)


def load_pdfs(data_dir: str = "data") -> List[Dict]:
	"""Extract text per page from all PDFs in `data_dir`.

	Returns a list of records:
	{"document": "Employee_Handbook.pdf", "page": 5, "text": "..."}
	"""
	pdf_paths = find_pdfs(data_dir)
	records: List[Dict] = []
	for path in pdf_paths:
		docname = os.path.basename(path)
		try:
			doc = fitz.open(path)
		except Exception:
			print(f"Warning: could not open PDF: {path}")
			continue

		for page_no in range(len(doc)):
			page = doc.load_page(page_no)
			try:
				text = page.get_text("text")
			except Exception:
				text = ""

			if not text:
				try:
					blocks = page.get_text("blocks")
					if isinstance(blocks, list):
						text = "\n\n".join([b[4] for b in blocks if len(b) > 4 and isinstance(b[4], str)])
				except Exception:
					text = ""

			# clean whitespace and preserve paragraphs
			lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
			text = "\n".join(lines)

			records.append({
				"document": docname,
				"page": page_no + 1,  # 1-based
				"text": text,
			})

		doc.close()

	return records


if __name__ == "__main__":
	import json
	recs = load_pdfs()
	print(f"Loaded {len(recs)} pages from PDFs in data/")
	if recs:
		print(json.dumps(recs[0], indent=2))

