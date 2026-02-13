from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.llm_service import LLMService
from app.utils.chunking import chunk_text
import time

class RAGService:
    def __init__(self):
        self.embedder = EmbeddingService()
        self.store = VectorStore()
        self.llm = LLMService()

    def index_document(self, text: str):
        chunks = chunk_text(text)
        embeddings = self.embedder.embed(chunks)
        self.store.add(embeddings, chunks)

    def generate_answer(self, question: str, session_id: str):
        if len(self.store.texts) == 0:
            return "No documents indexed. Please upload a document first."

        start = time.time()

        q_embedding = self.embedder.embed([question])[0]
        contexts = self.store.search(q_embedding)

        if not contexts:
            return "No relevant context found."

        context_block = "\n\n".join(contexts)

        prompt = f"""
Answer ONLY using the context below.
If answer is not in context, say "Not found in context."

Context:
{context_block}

Question:
{question}
"""

        answer = self.llm.generate(prompt)

        end = time.time()
        print(f"Latency: {end - start:.3f}s")

        return answer
