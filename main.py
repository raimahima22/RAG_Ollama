from src.rag_pipeline import RAGPipeline

if __name__ == "__main__":
    rag = RAGPipeline()

    while True:
        query = input("\nAsk a question (or 'exit'): ")
        if query.lower() == "exit":
            break

        answer = rag.query(query)
        print("\nAnswer:\n", answer)