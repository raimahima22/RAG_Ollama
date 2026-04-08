from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(texts):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,      # Slightly larger
        chunk_overlap=150,   # More overlap helps
        separators=["\n\n", "\n", ".", "!", "?", " ", ""]
    )
    
    chunks = []
    for text in texts:
        if text.strip():  # Skip empty files
            chunks.extend(splitter.split_text(text))
    
    return chunks