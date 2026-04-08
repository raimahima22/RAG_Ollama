from pathlib import Path

def load_data(data_path="data"):
    texts = []
    
    for file in Path(data_path).rglob("*.txt"):
        with open(file, "r", encoding="utf-8") as f:
            texts.append(f.read())
    
    return texts