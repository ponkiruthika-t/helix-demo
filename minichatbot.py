from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. LLM — fused with Groq via LangChain
llm = ChatGroq(
    model="llama-3.3-70b-versatile",   # or "mixtral-8x7b-32768", "gemma2-9b-it"
    temperature=0.7,
    max_tokens=1024,
)

# 2. Prompt Template — system + history + human input
prompt = ChatPromptTemplate.from_messages([
    SystemMessage(content="You are a helpful, concise assistant. Answer clearly."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

# 3. Output Parser
parser = StrOutputParser()

# 4. Chain — LangChain LCEL pipeline
chain = prompt | llm | parser

# 5. In-memory conversation history
history: list = []

def chat(user_input: str) -> str:
    response = chain.invoke({
        "history": history,
        "input": user_input,
    })
    # Update history with the new turn
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response))
    return response


def main():
    print("=== LangChain + Groq Chatbot ===")
    print("Type 'quit' or 'exit' to stop. Type 'clear' to reset memory.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            history.clear()
            print("[Memory cleared]\n")
            continue

        response = chat(user_input)
        print(f"AI: {response}\n")


if __name__ == "__main__":
    main()