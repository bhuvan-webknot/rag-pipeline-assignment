import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

PDF_PATH = "./aws-overview.pdf"
TOP_K = 3
sep = '=' * 50

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = OllamaLLM(model="qwen3-vl:4b")


def load_documents():
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    valid_docs = [d for d in docs if d.page_content.strip() and len(d.page_content.strip()) > 10]
    print(f"Loaded {len(valid_docs)} valid pages (from {len(docs)} total)")
    return valid_docs


def create_chunks(docs, strategy, chunk_size, chunk_overlap):
    if strategy == "fixed":
        separators = ["\n\n", "\n", ". ", " "]
    elif strategy == "semantic":
        separators = ["\n\n\n", "\n\n", "\n", ". ", " "]
    else:  # overlapping
        separators = ["\n\n", "\n", ". ", " "]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators
    )
    return splitter.split_documents(docs)


def create_db(chunks, name):
    persist_dir = f"chroma_{name}"
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
    print(f"Creating {name} DB with {len(chunks)} chunks")
    return Chroma.from_documents(documents=chunks, embedding=embedding_model, persist_directory=persist_dir)


def run_query(db, query, strategy_name):
    retriever = db.as_retriever(search_kwargs={"k": TOP_K})
    docs = retriever.invoke(query)

    print(f"\n{sep}")
    print(f"STRATEGY: {strategy_name}")
    print(f"{sep}")

    print(f"\n--- Retrieved {len(docs)} Chunks ---")
    for i, doc in enumerate(docs):
        print(f"\n[Chunk {i+1}] {doc.page_content[:300]}...")

    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = PromptTemplate.from_template("Context: {context}\n\nQuestion: {question}\n\nAnswer:")
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": query})

    print("\n--- LLM Response ---")
    print(response)
    return docs, response


def main():
    docs = load_documents()

    fixed_chunks = create_chunks(docs, "fixed", 400, 0)
    overlap_chunks = create_chunks(docs, "overlapping", 400, 200)
    semantic_chunks = create_chunks(docs, "semantic", 1200, 100)

    fixed_db = create_db(fixed_chunks, "fixed")
    overlap_db = create_db(overlap_chunks, "overlap")
    semantic_db = create_db(semantic_chunks, "semantic")

    query = "What are the main AWS services mentioned in the document and their key features?"

    print(f"\n{'#' * 60}")
    print(f"QUERY: {query}")
    print(f"{'#' * 60}")

    run_query(fixed_db, query, "Fixed (400 chars, 0 overlap)")
    run_query(overlap_db, query, "Overlapping (400 chars, 200 overlap)")
    run_query(semantic_db, query, "Semantic (1200 chars, 100 overlap)")


if __name__ == "__main__":
    main()