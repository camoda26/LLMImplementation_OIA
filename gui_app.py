import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
llm = init_chat_model("gpt-6-luna", model_provider="openai", api_key=os.getenv("OPEN_AI_KEY"))

st.title("Study Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "tokens" not in st.session_state:
    st.session_state.tokens = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def track_tokens(response):
    usage = response.usage_metadata or {}
    st.session_state.tokens["input_tokens"] += usage.get("input_tokens", 0)
    st.session_state.tokens["output_tokens"] += usage.get("output_tokens", 0)
    st.session_state.tokens["reasoning_tokens"] += (usage.get("output_token_details") or {}).get("reasoning", 0)


for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_text = st.chat_input("Ask a question or a topic to study...")

if user_text:
    st.chat_message("user").write(user_text)
    st.session_state.messages.append({"role": "user", "content": user_text})

    route_res = llm.invoke([
        {"role": "system",
         "content": "Reply ONLY with STUDY (if user wants to study/review a topic) or CHAT (for anything else)."},
        {"role": "user", "content": user_text}
    ])
    track_tokens(route_res)
    route = route_res.content.strip().upper()

    if route == "STUDY":
        step1 = llm.invoke(
            [{"role": "system", "content": "Write a short summary of the topic."}] + st.session_state.messages)
        track_tokens(step1)

        step2 = llm.invoke([
            {"role": "system", "content": "Create 2 short quiz questions based on this summary."},
            {"role": "user", "content": step1.content}
        ])
        track_tokens(step2)

        answer = f"**[{route}]**\n\n{step1.content}\n\n**Quiz:**\n{step2.content}"
    else:
        res = llm.invoke(
            [{"role": "system", "content": "You are a helpful study tutor. Be brief."}] + st.session_state.messages)
        track_tokens(res)
        answer = f"**[{route}]**\n\n{res.content}"

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").write(answer)

st.sidebar.header("Total Token Usage")
st.sidebar.write(st.session_state.tokens)
