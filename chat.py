import os
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA

load_dotenv()

def ask_nexus(query):
    # 1. Setup Embeddings and Vector Store
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    # 2. Setup the LLM (Gemini)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3)

    # 3. Create the Retrieval Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever()
    )

    # 4. Get the answer
    result = qa_chain.invoke(query)
    return result["result"]

if __name__ == "__main__":
    user_query = input("Ask NexusAI something about your document: ")
    print("\nThinking...")
    print(f"\nNexusAI: {ask_nexus(user_query)}")