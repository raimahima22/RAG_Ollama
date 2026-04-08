from ollama import Client

# ================== CONFIG ==================
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "gemma2:2b"          # ← Very light & good quality
# ===========================================

def generate_answer(query, docs):
    if not docs:
        return "No relevant documents found above threshold."

    context = "\n\n".join([doc.page_content for doc in docs])

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer ONLY using the provided context. "
                       "If the answer is not in the context, say 'I don't have enough information.'"
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}"
        }
    ]

    try:
        client = Client(host=OLLAMA_BASE_URL)
        response = client.chat(model=MODEL_NAME, messages=messages)
        return response.message.content

    except Exception as e:
        error = str(e).lower()
        if "not found" in error or "404" in error:
            return f" Model '{MODEL_NAME}' not found.\nPlease run: `ollama pull {MODEL_NAME}`"
        elif "memory" in error:
            return "Still not enough memory. Try 'llama3.2:1b' instead."
        elif "connection" in error:
            return "Cannot connect to Ollama. Run `ollama serve`"
        else:
            return f" Error: {str(e)}"