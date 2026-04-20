from langchain_core.language_models.llms import LLM
from typing import Optional, List

# 🔹 Custom simple LLM (no API)
class SimpleLLM(LLM):

    @property
    def _llm_type(self) -> str:
        return "simple-llm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:

        prompt = prompt.lower()

        if "hello" in prompt or "hi" in prompt:
            return "Hello! How can I help you?"
        elif "how are you" in prompt:
            return "I am fine! How can I help you?"
        elif "your name" in prompt:
            return "I am a LangChain chatbot."
        elif "ai" in prompt:
            return "AI means machines that can think and learn."
        elif "project" in prompt:
            return "This is a simple chatbot project using LangChain."
        else:
            return "Sorry, I didn’t understand that."
chat = SimpleLLM()

print("⚡ LangChain Chatbot Ready! Type 'exit' to stop.\n")
while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chatbot: Bye 👋")
        break

    response = chat.invoke(user_input)
    print("Chatbot:", response)