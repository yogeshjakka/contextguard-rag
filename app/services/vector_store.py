import faiss
import numpy as np

class VectorStore:
    def __init__(self, dim=384):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []

    def add(self, embeddings, texts):
        embeddings = np.array(embeddings).astype("float32")
        self.index.add(embeddings)
        self.texts.extend(texts)

    def search(self, embedding, k=3):
        embedding = np.array([embedding]).astype("float32")
        D, I = self.index.search(embedding, k)
        return [self.texts[i] for i in I[0] if i < len(self.texts)]
