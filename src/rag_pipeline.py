# src/rag_pipeline.py
from src.loader import load_data
from src.splitter import split_documents
from src.embeddings import get_embedding_model
from src.vectorstore import create_vectorstore, load_vectorstore
from src.retriever import get_retriever   # updated
from src.generator import generate_answer

import os

class RAGPipeline:
    def __init__(self, top_k=4, similarity_threshold=0.5):  # Better defaults
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        self.embedding_model = get_embedding_model()

        if not os.path.exists("chroma_db"):
            print("Creating new vector store...")
            texts = load_data()
            if not texts:
                raise ValueError("No .txt files found in 'data/' folder!")
            chunks = split_documents(texts)
            print(f"Created {len(chunks)} chunks")
            self.vectorstore = create_vectorstore(chunks, self.embedding_model)
        else:
            print("Loading existing vector store...")
            self.vectorstore = load_vectorstore(self.embedding_model)

        self.retriever = get_retriever(
            self.vectorstore, 
            top_k=self.top_k, 
            similarity_threshold=self.similarity_threshold
        )

    def query(self, question: str):
        docs = self.retriever(question)
        
        if not docs:
            print("No documents passed the similarity threshold.")
            return "I couldn't find any relevant information in the documents for this question."

        # Generate answer
        answer = generate_answer(question, docs)
        return answer