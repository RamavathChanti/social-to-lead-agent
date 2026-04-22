# rag_pipeline.py
# Handles the Retrieval-Augmented Generation (RAG) part of the agent.
#
# How it works:
#   1. Load the local knowledge base (autostream_kb.md)
#   2. Split the text into smaller chunks
#   3. Convert chunks into embeddings using a local sentence-transformer model
#   4. Store everything in a FAISS vector index
#   5. On each query, find the most relevant chunks and return them
#
# Using sentence-transformers/all-MiniLM-L6-v2 for embeddings because
# it's small, fast, and doesn't need an API key.

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# path to our knowledge base file
KB_PATH = Path(__file__).parent.parent / "knowledge_base" / "autostream_kb.md"

# using a lightweight local embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# cache the vector store so we don't rebuild it on every call
_vectorstore = None


def _build_vectorstore():
    """Loads the KB, splits it into chunks and builds a FAISS index."""

    # load the markdown file
    loader = TextLoader(str(KB_PATH), encoding="utf-8")
    raw_docs = loader.load()

    # first split by markdown headers to keep sections clean
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ]
    )
    # then further split any large chunks by character count
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)

    md_chunks = header_splitter.split_text(raw_docs[0].page_content)
    docs = char_splitter.split_documents(md_chunks)

    # create embeddings and build the FAISS index
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore


def get_vectorstore():
    """Returns the vector store, building it on first call."""
    global _vectorstore
    if _vectorstore is None:
        print("[RAG] Loading knowledge base and building vector index...")
        _vectorstore = _build_vectorstore()
        print("[RAG] Vector store ready.")
    return _vectorstore


def retrieve(query: str, k: int = 3) -> str:
    """
    Search the knowledge base for the most relevant chunks.

    Args:
        query: the user's question
        k: number of chunks to return (default 3)

    Returns:
        a string with the relevant chunks joined together
    """
    vs = get_vectorstore()
    results = vs.similarity_search(query, k=k)

    if not results:
        return "No relevant information found in the knowledge base."

    # join the chunks with a separator so the LLM can read them clearly
    context = "\n\n---\n\n".join(doc.page_content for doc in results)
    return context
