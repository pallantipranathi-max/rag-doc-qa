import os
from pypdf import PdfReader


def chunk_text(
    text: str,
    source: str,
    page: int,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """
    Splits the text into chunks of specified size with overlap.

    Args:
        text (str): The text to be chunked.
        source (str): The source of the text (e.g., file name).
        page (int): The page number from which the text was extracted.
        chunk_size (int): The maximum size of each chunk.
        overlap (int): The number of overlapping characters between chunks.

    Returns:
        list[dict]: A list of dictionaries containing the chunked text and metadata.
    """
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:  # Only append non-empty chunks
            chunks.append({
                "text": chunk,
                "source": source,
                "page": page,
            })
        start += chunk_size - overlap

    return chunks


def chunk_pdf(
    file_path: str,
    chunk_size: int = 500,
    overlap: int = 100,
    source_name: str | None = None,
) -> list[dict]:
    reader = PdfReader(file_path)
    source = source_name or os.path.basename(file_path)
    all_chunks = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        page_chunks = chunk_text(
            raw_text,
            source=source,
            page=page_num,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(page_chunks)

    return all_chunks
