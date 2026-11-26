import os
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()  # Load environment variables from .env file

ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")


def get_embedding(text: str) -> list[float]:
    res = ai_client.models.embed_content(model="gemini-embedding-001", contents=text)
    return res.embeddings[0].values


def add_chunks(chunks: list[dict]) -> int:
    for idx, chunk in enumerate(chunks):
        document_id = f"{chunk['source']}_page_{chunk['page']}_chunk_{idx}"
        embedding = get_embedding(chunk['text'])
        collection.upsert(
            ids=[document_id],
            embeddings=[embedding],
            documents=[chunk['text']],
            metadatas=[{"source": chunk["source"], "page": chunk["page"]}]
        )
    return len(chunks)


def search_chunks(query: str, top_k: int = 3) -> list[dict]:
    query_embedding = get_embedding(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return [
        {"text": doc, "metadata": metadata}
        for doc, metadata in zip(results['documents'][0], results['metadatas'][0])
    ]
