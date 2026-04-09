import os
import time
import shutil
import chromadb
import fitz
from sentence_transformers import SentenceTransformer

CHUNK_SIZE    = 400
CHUNK_OVERLAP = 50
TOP_K         = 3
DATA_FOLDER   = "data"
STORE_FOLDER  = "vector_store"

print("  [RAG] Loading embedding model...")
embedder   = SentenceTransformer("all-MiniLM-L6-v2")
print("  [RAG] Embedding model ready.")

chroma     = chromadb.PersistentClient(path=STORE_FOLDER)
collection = chroma.get_or_create_collection(
    name="fastapi_docs",
    metadata={"hnsw:space": "cosine"}
)


def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_pdf(path):
    text  = ""
    doc   = fitz.open(path)
    pages = len(doc)
    for i, page in enumerate(doc):
        text += f"\n[Page {i+1}]\n{page.get_text()}"
    doc.close()
    print(f"  [RAG] PDF read: {pages} pages from {os.path.basename(path)}")
    return text


def load_documents(folder=DATA_FOLDER):
    docs = []
    if not os.path.exists(folder):
        print(f"  [RAG] No data/ folder found.")
        return docs
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        if filename.endswith(".txt"):
            text = read_txt(path)
            docs.append({"filename": filename, "text": text})
            print(f"  [RAG] Loaded TXT: {filename} ({len(text)} chars)")
        elif filename.endswith(".pdf"):
            text = read_pdf(path)
            docs.append({"filename": filename, "text": text})
            print(f"  [RAG] Loaded PDF: {filename} ({len(text)} chars)")
    return docs


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start  = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def index_documents():
    existing = collection.count()
    if existing > 0:
        print(f"  [RAG] Already indexed ({existing} chunks). Skipping.")
        return

    docs = load_documents()
    if not docs:
        print("  [RAG] No documents to index.")
        return

    all_chunks = []
    all_ids    = []
    all_meta   = []

    for doc in docs:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{doc['filename']}_chunk_{i}")
            all_meta.append({"source": doc["filename"], "chunk": i})

    print(f"  [RAG] Embedding {len(all_chunks)} chunks...")
    embeddings = embedder.encode(all_chunks).tolist()

    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        ids=all_ids,
        metadatas=all_meta,
    )
    print(f"  [RAG] Indexed {len(all_chunks)} chunks successfully.")


def retrieve(question, top_k=TOP_K, min_relevance=62.0):
    if collection.count() == 0:
        return None

    question_vector = embedder.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_vector,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    chunks    = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    similarities = [round((1 - (d / 2)) * 100, 1) for d in distances]

    if similarities[0] < min_relevance:
        return None

    context_parts = []
    for chunk, meta, sim in zip(chunks, metadatas, similarities):
        if sim >= min_relevance:
            context_parts.append(
                f"[Source: {meta['source']} | Relevance: {sim}%]\n{chunk}"
            )

    return "\n\n---\n\n".join(context_parts) if context_parts else None
def reindex_documents():
    global chroma, collection

    # Step 1 — Close ChromaDB connection first
    try:
        del collection
        del chroma
    except Exception:
        pass

    # Step 2 — Wait for Windows to release files
    time.sleep(1)

    # Step 3 — Delete vector store safely
    if os.path.exists(STORE_FOLDER):
        try:
            shutil.rmtree(STORE_FOLDER)
            print("  [RAG] Old index deleted.")
        except PermissionError:
            for root, dirs, files in os.walk(STORE_FOLDER, topdown=False):
                for file in files:
                    try:
                        os.remove(os.path.join(root, file))
                    except Exception:
                        pass
                for d in dirs:
                    try:
                        os.rmdir(os.path.join(root, d))
                    except Exception:
                        pass
            try:
                os.rmdir(STORE_FOLDER)
            except Exception:
                pass
            print("  [RAG] Old index deleted.")

    # Step 4 — Recreate fresh ChromaDB connection
    chroma     = chromadb.PersistentClient(path=STORE_FOLDER)
    collection = chroma.get_or_create_collection(
        name="fastapi_docs",          
        metadata={"hnsw:space": "cosine"}
    )
    print("  [RAG] Fresh collection created.")

    # Step 5 — Index directly
    docs = load_documents()
    if not docs:
        print("  [RAG] No documents found.")
        return

    all_chunks = []
    all_ids    = []
    all_meta   = []

    for doc in docs:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{doc['filename']}_chunk_{i}")
            all_meta.append({"source": doc["filename"], "chunk": i})

    print(f"  [RAG] Embedding {len(all_chunks)} chunks...")
    embeddings = embedder.encode(all_chunks).tolist()

    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        ids=all_ids,
        metadatas=all_meta,
    )
    print(f"  [RAG] Indexed {len(all_chunks)} chunks successfully.")

def is_indexed():
    return collection.count() > 0
