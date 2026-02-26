import os
import time
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA

load_dotenv()

def ask_nexus(query):
    print("\n... Accessing Vector Database ...")
    # 1. Setup Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    
    # 2. Connect to the "Memory"
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    # 3. Setup the Brain (Gemini 1.5)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3)

    # 4. Create the Thinking Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever()
    )

    # 5. Get the answer
    result = qa_chain.invoke(query)
    return result["result"]

if __name__ == "__main__":
    print("🤖 NexusAI is ready! Type 'exit' to stop.")
    while True:
        user_query = input("\n🫵 You: ")
        if user_query.lower() == "exit":
            break
        
        response = ask_nexus(user_query)
        print(f"🤖 NexusAI: {response}")