import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import setup_prompt, generate_response

st.set_page_config(page_title="Multilingual Chatbot", layout="centered")
st.title("🤖 Multilingual Chatbot (English & فارسی)")

language = st.selectbox("🌐 Choose language / زبان را انتخاب کنید:", ["English", "فارسی"])
tone = st.selectbox("🎭 Tone / لحن:", ["Formal / رسمی", "Friendly / دوستانه"])

@st.cache_resource
def load_model(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    return tokenizer, model

if language == "فارسی":
    tokenizer, model = load_model("HooshvareLab/gpt2-fa")
else:
    tokenizer, model = load_model("distilgpt2")

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("✍️ Your question / سوال شما:")

if user_input:
    with st.spinner("🤖 Generating response... / در حال پاسخ‌گویی..."):
        prompt = setup_prompt(user_input, st.session_state.history, tone, language)
        reply = generate_response(prompt, tokenizer, model)
        st.session_state.history.append((user_input, reply))

    st.markdown("### 💬 Response / پاسخ:")
    st.success(reply)

if st.session_state.history:
    st.markdown("### 🕓 Chat History / تاریخچه گفتگو:")
    for q, a in reversed(st.session_state.history[-5:]):
        st.markdown(f"**You:** {q}")
        st.markdown(f"**Bot:** {a}")
        st.markdown("---")
