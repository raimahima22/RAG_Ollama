from langchain_chroma import Chroma

def create_vectorstore(chunks, embedding_model):
    return Chroma.from_texts(
        texts=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

def load_vectorstore(embedding_model):
    return Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )