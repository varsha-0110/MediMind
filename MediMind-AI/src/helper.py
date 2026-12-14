from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf_documents(data_dir: str | Path):
    """Load all PDF reference documents from the configured data directory."""
    pdf_paths = sorted(Path(data_dir).glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF reference documents found in {data_dir}")
    return [document for path in pdf_paths for document in PyPDFLoader(str(path)).load()]


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    return splitter.split_documents(documents)


def download_hugging_face_embeddings():
    # This model produces 384-dimensional vectors; keep the Pinecone index at
    # the same dimension.
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
