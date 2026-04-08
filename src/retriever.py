# src/retriever.py
from typing import List
from langchain_core.documents import Document

def get_retriever(vectorstore, top_k: int = 3, similarity_threshold: float = None):
    """
    Returns a retriever that:
    - Gets top_k documents
    - Filters by cosine similarity (>= threshold)
    """
    def retrieve_with_threshold(query: str) -> List[Document]:
        # Use proper method with scores
        docs_with_scores = vectorstore.similarity_search_with_score(
            query, k=top_k
        )
        
        filtered_docs = []
        # print("\n--- Retrieval Debug ---")  # Helpful for debugging
        # for doc, distance in docs_with_scores:
        #     similarity =  distance  # Convert distance → similarity
        #     print(f" Similarity: {similarity:.4f} | "
        #           f"Content: {doc.page_content[:120]}...")
            
        #     if similarity >= similarity_threshold:
        #         # Attach similarity to metadata for later use
        #         doc.metadata["similarity"] = similarity
        #         filtered_docs.append(doc)
        
        # print(f"Filtered {len(filtered_docs)}/{len(docs_with_scores)} documents "
        #       f"(similarity >= {similarity_threshold})\n")
        
        return filtered_docs

    return retrieve_with_threshold