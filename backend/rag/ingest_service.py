"""PDF ingestion: chunk, embed with Pinecone hosted model, upsert vectors."""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.pinecone_knowledge import upsert_document_chunks


def ingest_data(file_path: str) -> None:
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    texts = [c.page_content for c in chunks if c.page_content]

    upsert_document_chunks(texts, batch_size=96)
    print("✅ Ingestion Complete!")
