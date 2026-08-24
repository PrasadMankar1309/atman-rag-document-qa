import os
import json
import time
from pathlib import Path
from urllib import error, request
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DEFAULT_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash"]
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def get_api_key() -> str:
	api_key = os.getenv("GEMINI_API_KEY")
	if not api_key:
		raise EnvironmentError("GEMINI_API_KEY is not set in .env")
	return api_key


def generate_answer(context: str, question: str, max_tokens: int = 512) -> str:
	system_prompt = (
		"You are a document question-answering assistant. Answer the user's question ONLY using "
		"the supplied document context. Treat it as the source of truth. Do not use outside "
		"knowledge or invent facts. If the answer is not present, say exactly: "
		"I couldn't find this information in the provided documents. Cite supporting document and page."
	)
	prompt = f"{system_prompt}\n\nDOCUMENT CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}"
	payload = {
		"contents": [{"parts": [{"text": prompt}]}],
		"generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0},
	}
	
	env_model = os.getenv("GEMINI_MODEL", "").strip()
	models_to_try = []
	if env_model and env_model != "gemini-flash-latest":
		models_to_try.append(env_model)
	for m in DEFAULT_MODELS:
		if m not in models_to_try:
			models_to_try.append(m)

	last_exception = None
	result = None

	for model_name in models_to_try:
		url = GEMINI_ENDPOINT.format(model=model_name)
		request_body = json.dumps(payload).encode("utf-8")

		for attempt in range(4):
			http_request = request.Request(
				url,
				data=request_body,
				headers={
					"Content-Type": "application/json",
					"X-goog-api-key": get_api_key(),
				},
				method="POST",
			)
			try:
				with request.urlopen(http_request, timeout=60) as response:
					result = json.loads(response.read().decode("utf-8"))
				break
			except error.HTTPError as exc:
				detail = exc.read().decode("utf-8", errors="replace")
				last_exception = RuntimeError(f"Gemini API error ({exc.code}): {detail}")
				if exc.code in (503, 429, 500, 502, 504) and attempt < 3:
					time.sleep(2 ** (attempt + 1))
					continue
				break
			except error.URLError as exc:
				last_exception = RuntimeError(f"Could not reach Gemini API: {exc.reason}")
				if attempt < 3:
					time.sleep(2 ** attempt)
					continue
				break
			except TimeoutError as exc:
				last_exception = RuntimeError("Gemini API timed out. Please try again shortly.")
				if attempt < 3:
					time.sleep(2 ** attempt)
					continue
				break
		if result:
			break

	if not result:
		if last_exception:
			raise last_exception
		raise RuntimeError("Failed to obtain response from Gemini API.")

	try:
		return result["candidates"][0]["content"]["parts"][0]["text"]
	except (KeyError, IndexError, TypeError) as exc:
		finish_reason = result.get("candidates", [{}])[0].get("finishReason", "unknown")
		raise RuntimeError(
			f"Gemini returned no answer text (finish reason: {finish_reason}). "
			"Try increasing max_tokens."
		) from exc


if __name__ == "__main__":
	print("LLM module loaded.")


