"""Create or refresh the Pinecone index from PDFs in MediMind-AI/data."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src.helper import download_hugging_face_embeddings, load_pdf_documents, split_documents


load_dotenv()


def main():
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is required to build the medical index")

    root = Path(__file__).resolve().parent
    documents = load_pdf_documents(root / "data")
    chunks = split_documents(documents)
    embeddings = download_hugging_face_embeddings()
    index_name = os.getenv("PINECONE_INDEX_NAME", "medical-chatbot")

    client = Pinecone(api_key=api_key)
    if not client.has_index(index_name):
        client.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud=os.getenv("PINECONE_CLOUD", "aws"),
                                region=os.getenv("PINECONE_REGION", "us-east-1")),
        )

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=index_name,
    )
    print(f"Indexed {len(chunks)} chunks from {len(documents)} pages into '{index_name}'.")


if __name__ == "__main__":
    main()
