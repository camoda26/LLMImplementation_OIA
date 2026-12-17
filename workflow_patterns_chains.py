import os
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


ingredients = input("What ingredients do you have in your fridge?: ")

print("\n[Step 1] Generating recipe...")
step1 = llm.invoke([
    {"role": "system", "content": "You are a cook. Suggest one simple recipe using the user's ingredients."},
    {"role": "user", "content": ingredients}
])
track_tokens(step1)

print("[Step 2] Adding time, tools, and tips...")
step2 = llm.invoke([
    {"role": "system",
     "content": "Read the recipe and list: 1) Estimated time, 2) Kitchen tools needed, and 3) Two short tips."},
    {"role": "user", "content": step1.content}
])
track_tokens(step2)

print("\n=== RECIPE ===")
print(step1.content)
print("\n=== EXTRA DETAILS ===")
print(step2.content)
print("\nTotal tokens:", tokens)
