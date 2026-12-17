import os
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("gpt-6-luna", model_provider="openai", api_key=os.getenv("OPEN_AI_KEY"))

tokens = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def track_tokens(response):
    usage = response.usage_metadata or {}
    tokens["input_tokens"] += usage.get("input_tokens", 0)
    tokens["output_tokens"] += usage.get("output_tokens", 0)
    tokens["reasoning_tokens"] += (usage.get("output_token_details") or {}).get("reasoning", 0)


def get_strengths(idea):
    return llm.invoke([
        {"role": "system", "content": "You are an optimistic analyst. List 3 strengths of this app or project idea."},
        {"role": "user", "content": idea}
    ])


def get_risks(idea):
    return llm.invoke([
        {"role": "system", "content": "You are a critical analyst. List 3 technical or business risks of this idea."},
        {"role": "user", "content": idea}
    ])


idea = input("Describe your app or project idea: ")

print("\n[Parallel] Analyzing strengths and risks...")
with ThreadPoolExecutor() as executor:
    future_strengths = executor.submit(get_strengths, idea)
    future_risks = executor.submit(get_risks, idea)

    res_strengths = future_strengths.result()
    res_risks = future_risks.result()

track_tokens(res_strengths)
track_tokens(res_risks)

print("[Aggregator] Creating final verdict...")
combined = f"Idea: {idea}\n\nStrengths:\n{res_strengths.content}\n\nRisks:\n{res_risks.content}"

final_res = llm.invoke([
    {"role": "system", "content": "Combine the strengths and risks into a short, balanced final verdict."},
    {"role": "user", "content": combined}
])
track_tokens(final_res)

print("\n=== FINAL VERDICT ===")
print(final_res.content)
print("\nTotal tokens:", tokens)
