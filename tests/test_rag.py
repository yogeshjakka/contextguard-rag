from app.services.rag_service import RAGService

class MockLLM:
    def generate(self, prompt: str) -> str:
        # Simulate correct grounded behavior
        if "Paris" in prompt:
            return "Paris"
        return "Not found in context."

def test_basic_retrieval():
    rag = RAGService()
    
    # Replace real LLM with mock
    rag.llm = MockLLM()

    rag.index_document("Paris is the capital of France.")

    response = rag.generate_answer(
        "What is the capital of France?",
        "test_session"
    )

    assert "Paris" in response
