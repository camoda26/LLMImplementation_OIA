import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("gpt-6-luna", model_provider="openai", api_key=os.getenv("OPEN_AI_KEY"))

messages = []
tokens = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def track_tokens(response):
    usage = response.usage_metadata or {}
    tokens["input_tokens"] += usage.get("input_tokens", 0)
    tokens["output_tokens"] += usage.get("output_tokens", 0)
    tokens["reasoning_tokens"] += (usage.get("output_token_details") or {}).get("reasoning", 0)


print("Study Assistant (type 'exit' to quit)\n")

while True:
    user_text = input("You: ")
    if user_text.lower() == "exit":
        break

    route_res = llm.invoke([
        {"role": "system",
         "content": "Reply ONLY with STUDY (if user wants to study/review a topic) or CHAT (for anything else)."},
        {"role": "user", "content": user_text}
    ])
    track_tokens(route_res)
    route = route_res.content.strip().upper()
    print(f"[Route: {route}]")

    messages.append({"role": "user", "content": user_text})

    if route == "STUDY":
        step1 = llm.invoke([{"role": "system", "content": "Write a short summary of the topic."}] + messages)
        track_tokens(step1)

        step2 = llm.invoke([
            {"role": "system", "content": "Create 2 short quiz questions based on this summary."},
            {"role": "user", "content": step1.content}
        ])
        track_tokens(step2)

        answer = f"{step1.content}\n\nQuiz:\n{step2.content}"
    else:
        res = llm.invoke([{"role": "system", "content": "You are a helpful study tutor. Be brief."}] + messages)
        track_tokens(res)
        answer = res.content

    messages.append({"role": "assistant", "content": answer})
    print(f"\nBot:\n{answer}\n")
    print("Total tokens:", tokens, "\n")
