import os
from google import genai
from dotenv import load_dotenv
from vector_store import search_chunks

load_dotenv()  # Load environment variables from .env file

ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def answer_question(    question: str, top_k: int = 3) -> dict:
    chunks = search_chunks(question, top_k=top_k)
    if not chunks:
        return {"answer": "No documents have been indexed yet.", "sources": []}
    context_blocks = [f"[Source: {chunk['metadata']['source']}, Page: {chunk['metadata']['page']}]\n{chunk['text']}" for chunk in chunks]
    context = "\n\n".join(context_blocks)


    prompt = f"""Answer the question using only the context below.
    Cite every claim using [Source: filename, Page X].
    If the answer is not in the context, reply: I cannot find that information in the provided documents.

Context: {context}

Question: {question}"""

    for model_name in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
        try:
            response = ai_client.models.generate_content(model=model_name, contents=prompt)
            answer = (response.text or "").strip()
            if answer:
                return {"answer": answer, "sources": [chunk["metadata"] for chunk in chunks]}
        except Exception as e:
            print(f"Model {model_name} failed: {e}")
            continue


    return {"answer": "AI service temporarily unavailable.", "sources": [chunk["metadata"] for chunk in chunks]}
