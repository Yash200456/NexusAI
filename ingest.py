import os
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

def ingest_pdf_to_pinecone(file_path):
    # 1. Initialize Gemini Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # 2. Load and Split PDF
    loader = PyPDFLoader(file_path)
    data = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(data)
    
    # 3. Connect to Pinecone and Upload
    index_name = os.getenv("PINECONE_INDEX_NAME")
    
    print(f"Uploading {len(docs)} chunks to Pinecone...")
    vector_store = PineconeVectorStore.from_documents(
        docs, 
        embeddings, 
        index_name=index_name
    )
    print("✅ Ingestion Complete!")

if __name__ == "__main__":
    # Change "data.pdf" to whatever your filename is!
    ingest_pdf_to_pinecone("data.pdf")