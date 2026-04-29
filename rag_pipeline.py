import os
import shutil
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder

# ========================= CONFIG =========================
PDF_PATH = "./aws-overview.pdf"
TOP_K = 6                    
FINAL_K = 3                  
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

sep = '=' * 60

# Models
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')

llm = OllamaLLM(model="qwen3-vl:4b", temperature=0.0)

# ====================== DOCUMENT LOADING ======================
def load_documents():
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    valid_docs = [d for d in docs if d.page_content.strip() and len(d.page_content.strip()) > 20]
    print(f"Loaded {len(valid_docs)} valid pages from PDF.")
    return valid_docs


def enrich_metadata(docs: List[Document]) -> List[Document]:
    """Add useful metadata for filtering"""
    for i, doc in enumerate(docs):
        doc.metadata["page"] = doc.metadata.get("page", i)
        doc.metadata["doc_type"] = "aws_overview"
    return docs


# ====================== CHUNKING ======================
def create_chunks(docs: List[Document]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ====================== VECTOR STORE ======================
def create_vector_db(chunks: List[Document], name: str = "hybrid"):
    persist_dir = f"chroma_{name}"
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)

    print(f"Creating Chroma vector DB: {name} with {len(chunks)} chunks...")
    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir
    )


# ====================== RETRIEVAL STRATEGIES ======================
def simple_vector_retrieval(db, query: str, k: int = TOP_K):
    """Baseline: Pure vector search"""
    retriever = db.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)


def hybrid_retrieval(db, chunks: List[Document], query: str, k: int = TOP_K):
    """Hybrid: BM25 + Vector Search"""
    vector_retriever = db.as_retriever(search_kwargs={"k": k})

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k

    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.6, 0.4]
    )
    return ensemble_retriever.invoke(query)


def rerank_documents(query: str, docs: List[Document], final_k: int = FINAL_K) -> List[Document]:
    """Simple Cross-Encoder Reranking"""
    if not docs:
        return docs

    # Prepare pairs for cross-encoder
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)

    # Attach scores and sort
    for doc, score in zip(docs, scores):
        doc.metadata["rerank_score"] = float(score)

    # Sort by rerank score descending
    reranked = sorted(docs, key=lambda x: x.metadata["rerank_score"], reverse=True)
    return reranked[:final_k]


def retrieve_with_metadata_filter(db, query: str, filter_dict: dict = None, k: int = TOP_K):
    """Example of metadata filtering"""
    search_kwargs = {"k": k}
    if filter_dict:
        search_kwargs["filter"] = filter_dict
    retriever = db.as_retriever(search_kwargs=search_kwargs)
    return retriever.invoke(query)


# ====================== RAG PIPELINE ======================
def run_rag(db, chunks, query: str, strategy_name: str, use_rerank=True, use_hybrid=True, metadata_filter=None):
    print(f"\n{sep}")
    print(f"STRATEGY: {strategy_name}")
    print(f"{sep}")

    # 1. Retrieval
    if metadata_filter:
        docs = retrieve_with_metadata_filter(db, query, metadata_filter)
    elif use_hybrid:
        docs = hybrid_retrieval(db, chunks, query)
    else:
        docs = simple_vector_retrieval(db, query)

    print(f"Retrieved {len(docs)} chunks (before reranking)")

    # 2. Optional Reranking
    if use_rerank and len(docs) > 1:
        print("Applying cross-encoder reranking...")
        docs = rerank_documents(query, docs, final_k=FINAL_K)
        print(f"After reranking: {len(docs)} chunks")

    # Print retrieved content
    print(f"\n--- Top {len(docs)} Retrieved Chunks ---")
    for i, doc in enumerate(docs):
        score = doc.metadata.get("rerank_score", "N/A")
        print(f"\n[Chunk {i+1} | Score: {str(score)}] Page {doc.metadata.get('page')}")
        print(doc.page_content[:350] + "..." if len(doc.page_content) > 350 else doc.page_content)

    # 3. Generate Answer
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = PromptTemplate.from_template(
        "You are a helpful AWS expert. Use only the provided context to answer accurately.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": query})

    print("\n--- LLM Response ---")
    print(response)
    print(f"{sep}\n")

    return docs, response

# ====================== MAIN ======================
def main():
    # Load & Prepare
    raw_docs = load_documents()
    enriched_docs = enrich_metadata(raw_docs)
    chunks = create_chunks(enriched_docs)

    # Create DB
    db = create_vector_db(chunks, name="aws_rag")

    query = "What are the main AWS services mentioned in the document and their key features?"

    print(f"\n{'#' * 70}")
    print(f"QUERY: {query}")
    print(f"{'#' * 70}\n")

    # ================== BEFORE (Baseline) =====================
    print("=== BASELINE: Simple Vector Search (No Hybrid, No Rerank) ===")
    run_rag(
        db=db,
        chunks=chunks,
        query=query,
        strategy_name="Baseline - Pure Vector Search",
        use_hybrid=False,
        use_rerank=False
    )

    # ================== AFTER (Improved) ==================
    print("=== IMPROVED: Hybrid + Reranking ===")
    run_rag(
        db=db,
        chunks=chunks,
        query=query,
        strategy_name="Hybrid (BM25 + Vector) + Cross-Encoder Reranking",
        use_hybrid=True,
        use_rerank=True
    )

    # Example: Metadata filtering
    print("=== METADATA FILTERED EXAMPLE ===")
    run_rag(
        db=db,
        chunks=chunks,
        query=query,
        strategy_name="Hybrid + Rerank + Metadata Filter (Page <= 30)",
        use_hybrid=True,
        use_rerank=True,
        metadata_filter={"page": {"$lte": 30}}
    )

if __name__ == "__main__":
    main()