import streamlit as st
from src.rag_pipeline import answer_question
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


st.set_page_config(page_title="RAG Document Q&A")

st.title("RAG Document Q&A System")
st.write("Ask questions about the provided PDF documents.")

if not os.getenv("GEMINI_API_KEY"):
	st.warning("GEMINI_API_KEY is not set. Add it to your local .env file before asking questions.")

question = st.text_area("Question", height=120)

if st.button("Ask Question"):
	if not question.strip():
		st.error("Please enter a question.")
	else:
		with st.spinner("Retrieving and generating answer..."):
			try:
				result = answer_question(question)
			except Exception as e:
				st.error(str(e))
				result = {"answer": "", "sources": []}

		st.subheader("Answer")
		st.write(result.get("answer", ""))

		st.subheader("Sources")
		sources = result.get("sources", [])
		if not sources:
			st.info("No supporting passage was found in the provided PDFs.")
		else:
			for i, s in enumerate(sources, start=1):
				st.markdown(f"**{i}. {s.get('document')}**  ")
				st.markdown(f"Page: {s.get('page')}  ")
				st.markdown(f"Chunk: {s.get('chunk_id')}  ")
