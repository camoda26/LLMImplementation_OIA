import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("gpt-6-luna", model_provider="openai", api_key=os.getenv("OPEN_AI_KEY"))

messages = [{"role": "system", "content": "You are a helpful assistant. Keep your answers brief."}]

print("Chatbot started (type 'exit' to quit)\n")

while True:
    user_text = input("You: ")
    if user_text.lower() == "exit":
        print("Goodbye!")
        break

    messages.append({"role": "user", "content": user_text})
    response = llm.invoke(messages)

    print(f"\nBot: {response.content}\n")
    messages.append({"role": "assistant", "content": response.content})
