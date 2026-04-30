# import os
# from dotenv import load_dotenv
# from langchain_openai import OpenAIEmbeddings
# from langchain_qdrant import QdrantVectorStore
# from qdrant_client import QdrantClient

# load_dotenv()

# def test_retrieval(user_query):
#     print(f"Searching for: {user_query}")
    
#     # 1. Connect to the existing Qdrant collection
#     client = QdrantClient(url="http://localhost:6333")
#     embeddings = OpenAIEmbeddings()
    
#     vectorstore = QdrantVectorStore(
#         client=client,
#         collection_name="personal_emails",
#         embedding=embeddings  # Fixed: singular 'embedding'
#     )
    
#     # 2. Perform a Similarity Search
#     # This finds the 'chunks' that are mathematically closest to your query
#     results = vectorstore.similarity_search(user_query, k=3)
    
#     print("\n--- Top 3 Results Found ---")
#     for i, res in enumerate(results):
#         print(f"\nResult {i+1}:")
#         print(res.page_content[:500]) # Print first 500 characters
#         print(f"Metadata: {res.metadata}")

# if __name__ == "__main__":
#     # Hardcoded query so it runs immediately without waiting for you to type
#     query = "Any updates from fhpl?"
    
#     # If you want it to ask you for a new question every time, use this instead:
#     # query = input("Enter your search query: ")
    
#     test_retrieval(query)





# ------------------Similarity with Score (so we can see how bad the AI's guesses are) and Maximal Marginal Relevance (MMR) search.-------------------

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

load_dotenv()

def test_retrieval(user_query):
    print(f"Searching for: '{user_query}'\n")
    
    client = QdrantClient(url="http://localhost:6333")
    embeddings = OpenAIEmbeddings()
    
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name="personal_emails",
        embedding=embeddings
    )
    
    # ADVANCED TECHNIQUE 1: Retrieve with Scores to debug accuracy
    print("--- STANDARD SEARCH (With Scores) ---")
    results_with_scores = vectorstore.similarity_search_with_score(user_query, k=3)
    
    for i, (doc, score) in enumerate(results_with_scores):
        # A lower score is usually better in distance metrics, but Qdrant uses Cosine Similarity (closer to 1.0 is better)
        print(f"\nResult {i+1} | Confidence Score: {score:.4f}")
        print(f"Snippet: {doc.page_content[:300].strip()}...")
        
    # ADVANCED TECHNIQUE 2: Maximal Marginal Relevance (MMR)
    # This fetches 20 documents in the background, then picks the 3 most diverse ones
    print("\n--- MMR SEARCH (Diverse Results) ---")
    mmr_results = vectorstore.max_marginal_relevance_search(user_query, k=3, fetch_k=20)
    
    for i, res in enumerate(mmr_results):
        print(f"\nMMR Result {i+1}:")
        print(res.page_content[:300].strip())

if __name__ == "__main__":
    query = "Darryl" # Start with just the keyword to test the database limits
    test_retrieval(query)