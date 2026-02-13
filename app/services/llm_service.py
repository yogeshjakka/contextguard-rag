class LLMService:
    def generate(self, prompt: str) -> str:
        # Simple demo response logic
        if "Paris" in prompt:
            return "Paris"
        return "Mock response."
