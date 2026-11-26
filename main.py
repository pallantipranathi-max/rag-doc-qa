import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from chunker import chunk_pdf
from vector_store import add_chunks
from rag_engine import answer_question

app=FastAPI(title="RAG Document Q&A API")

class AskRequest(BaseModel):
    question: str
    top_k: int = 3

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF files are supported.")
    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(content)
        temp_file_path = temp_file.name

    try:
        chunks = chunk_pdf(temp_file_path)
        for chunk in chunks:
            chunk["source"] = file.filename
        count = add_chunks(chunks)
        return {"filename": file.filename, "chunks_indexed": count}
    
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


@app.post("/rag/ask")
def ask_rag(payload: AskRequest):
    response = answer_question(payload.question, top_k=payload.top_k)
    return response

@app.get("/")
async def root():
    return {"status": "ok"}