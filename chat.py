import os
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

def ask_nexus(query):
    print("\n... Searching Vector Database ...")
    
    # 1. Setup Embeddings & DB Connection
  embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    # 2. MANUALLY retrieve the most relevant chunks (Top 3)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(query)
    
    # Combine the text from the retrieved documents into one string
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # 3. Setup the Brain (Gemini 1.5)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3)

    # 4. Create the precise prompt to prevent hallucinations
    prompt = f"""
    You are NexusAI, a precise enterprise assistant. 
    Answer the user's question using ONLY the context provided below. 
    If the answer is not in the context, simply say "I cannot find the answer in the provided documents."

    Context:
    {context}

    Question: {query}
    """

    # 5. Ask Gemini and get the exact response
    result = llm.invoke(prompt)
    return result.content

if __name__ == "__main__":
    print("🤖 NexusAI is ready! Type 'exit' to stop.")
    while True:
        user_query = input("\n🫵 You: ")
        if user_query.lower() == "exit":
            break
        
        response = ask_nexus(user_query)
        print(f"🤖 NexusAI: {response}")