import re
import uuid
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import (
    PDF_PATH,
    CHROMA_PATH,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

COLLECTION_NAME = "constitution"


def extract_text_from_pdf(pdf_path):
    reader = PdfReader(str(pdf_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def build_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )

    documents = []

    for page_data in pages:
        page_number = page_data["page"]
        text = page_data["text"]

        chunks = splitter.split_text(text)

        for i, chunk in enumerate(chunks):
            documents.append({
                "id": str(uuid.uuid4()),
                "text": chunk,
                "page": page_number,
                "chunk_index": i
            })

    return documents


def build_index():
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    pages = extract_text_from_pdf(PDF_PATH)
    documents = build_documents(pages)

    if not documents:
        raise ValueError("No text could be extracted from the PDF.")

    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [doc["text"] for doc in documents]
    embeddings = model.encode(texts).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    collection.add(
        ids=[doc["id"] for doc in documents],
        documents=[doc["text"] for doc in documents],
        metadatas=[
            {
                "page": doc["page"],
                "chunk_index": doc["chunk_index"]
            }
            for doc in documents
        ],
        embeddings=embeddings
    )

    print(f"Indexed {len(documents)} chunks from {len(pages)} pages.")


if __name__ == "__main__":
    build_index()