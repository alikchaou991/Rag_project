import chromadb
from sentence_transformers import SentenceTransformer

from app.config import CHROMA_PATH, EMBEDDING_MODEL, TOP_K

COLLECTION_NAME = "constitution"

model = SentenceTransformer(EMBEDDING_MODEL)
client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client.get_or_create_collection(name=COLLECTION_NAME)


def retrieve_context(query, top_k=TOP_K):
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    chunks = []
    for doc, meta in zip(documents, metadatas):
        chunks.append({
            "text": doc,
            "page": meta.get("page"),
            "chunk_index": meta.get("chunk_index")
        })
    print("Collection count:", collection.count())

    return chunks