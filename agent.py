# import os
# from dotenv import load_dotenv
# from typing import TypedDict
# from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# from langchain_qdrant import QdrantVectorStore
# from qdrant_client import QdrantClient
# from langgraph.graph import StateGraph, START, END

# load_dotenv()

# # 1. Define the Graph State (The Agent's Memory)
# class GraphState(TypedDict):
#     question: str
#     context: str
#     answer: str

# # 2. Initialize Vector DB and LLM
# print("Initializing Database and LLM...")
# client = QdrantClient(url="http://localhost:6333")
# vectorstore = QdrantVectorStore(
#     client=client,
#     collection_name="personal_emails",
#     embedding=OpenAIEmbeddings()
# )
# # Use gpt-3.5-turbo (or gpt-4o-mini) for fast, cheap responses
# llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0) 

# # 3. Define the "Retriever" Worker
# def retrieve_node(state: GraphState):
#     question = state["question"]
#     # Fetch top 3 results using MMR
#     docs = vectorstore.max_marginal_relevance_search(question, k=3, fetch_k=20)
#     # Stitch the text together into one big paragraph
#     context = "\n\n".join([doc.page_content for doc in docs])
#     return {"context": context}

# # 4. Define the "Generator" Worker
# def generate_node(state: GraphState):
#     question = state["question"]
#     context = state["context"]
    
#     # The crucial instructions for your AI
#     prompt = f"""You are a highly intelligent personal assistant. 
#     Use the following snippets from the user's personal emails to answer their question.
#     If you don't know the answer based on the context, just say "I don't have enough information in your recent emails to answer that."
    
#     Email Context:
#     {context}
    
#     User Question: {question}
    
#     Answer:"""
    
#     response = llm.invoke(prompt)
#     return {"answer": response.content}

# # 5. Connect the Nodes into a Graph Pipeline
# workflow = StateGraph(GraphState)
# workflow.add_node("retrieve", retrieve_node)
# workflow.add_node("generate", generate_node)

# workflow.add_edge(START, "retrieve")
# workflow.add_edge("retrieve", "generate")
# workflow.add_edge("generate", END)

# # Compile the final application
# app = workflow.compile()

# # 6. The Chat Loop
# if __name__ == "__main__":
#     print("\n✅ Agentic RAG Bot is Live! (Type 'quit' to exit)")
#     print("-" * 50)
    
#     while True:
#         user_input = input("\nYou: ")
#         if user_input.lower() in ['quit', 'exit']:
#             print("Shutting down bot...")
#             break
            
#         print("Bot is thinking...")
#         # Pass the question into the LangGraph pipeline
#         result = app.invoke({"question": user_input})
        
#         print(f"\nBot: {result['answer']}")


# --------------using checkpoint for memory

import os
import operator
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver  # <-- NEW: LangGraph Memory

load_dotenv()

# 1. Update the Graph State (Added chat_history with an 'append' operator)
class GraphState(TypedDict):
    question: str
    context: str
    chat_history: Annotated[list, operator.add] 
    answer: str

# 2. Initialize Vector DB and LLM
print("Initializing Database and LLM...")
client = QdrantClient(url="http://localhost:6333")
vectorstore = QdrantVectorStore(
    client=client,
    collection_name="personal_emails",
    embedding=OpenAIEmbeddings()
)
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0) 

# 3. The "Retriever" Worker
def retrieve_node(state: GraphState):
    question = state["question"]
    docs = vectorstore.max_marginal_relevance_search(question, k=3, fetch_k=20)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"context": context}

# 4. The "Generator" Worker (Now reads and writes history)
# 4. The "Generator" Worker (Updated Prompt)
def generate_node(state: GraphState):
    question = state["question"]
    context = state["context"]
    
    # Safely get history
    history = state.get("chat_history", [])
    history_text = "\n".join(history) if history else "No previous conversation yet."
    
    # THE FIX: Updated prompt instructions
    prompt = f"""You are a highly intelligent personal assistant. 
    You have access to two distinct sources of information:
    1. Previous Conversation (your memory of our chat).
    2. Retrieved Email Context (database search results).
    
    Instructions:
    - If the user asks about something we just discussed (e.g., "what was my question?", "who is this?"), answer using the Previous Conversation.
    - If the user asks a new question about their data, answer using the Retrieved Email Context.
    - Only if NEITHER source contains the answer should you say "I don't have enough information."
    
    --- Previous Conversation ---
    {history_text}
    
    --- Retrieved Email Context ---
    {context}
    
    --- Current Question ---
    User: {question}
    
    Answer:"""
    
    response = llm.invoke(prompt)
    
    new_memory = [f"User: {question}", f"Bot: {response.content}"]
    return {"answer": response.content, "chat_history": new_memory}


# 5. Connect the Nodes
workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# 6. Compile WITH Memory
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# 7. The Chat Loop
if __name__ == "__main__":
    print("\n✅ Agentic RAG Bot with MEMORY is Live! (Type 'quit' to exit)")
    print("-" * 50)
    
    # We define a thread_id. In a real web app, this would be the user's session ID.
    config = {"configurable": {"thread_id": "session_01"}}
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['quit', 'exit']:
            print("Shutting down bot...")
            break
            
        print("Bot is thinking...")
        # Notice we pass the 'config' so LangGraph knows to save and load memory for this thread
        result = app.invoke({"question": user_input}, config=config)
        
        print(f"\nBot: {result['answer']}")