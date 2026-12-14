"""Part E4: offline Streamlit customer-care console."""

import json
from pathlib import Path

import streamlit as st
import pandas as pd

from guards import guard
from rag import (
    make_chunks,
    answer_question,
    SYSTEM_PROMPT
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="Airtel Care Desk", page_icon="📞")

st.title("Airtel Customer Care Desk")
st.write("Ask a telecom support question using the local knowledge base.")

@st.cache_resource
def load_retrieval():
    articles = pd.read_csv(DATA / "kb_articles.csv")
    chunks = make_chunks(articles, "article")

    with open(OUTPUTS / "rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)

    return chunks, choice


chunks, choice = load_retrieval()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)

    if decision != "allow":
        message = "Blocked: " + decision
        st.warning(message)
        outcome = message
    else:
        answer, _ = answer_question(
            question,
            chunks,
            int(choice["k"]),
            float(choice["threshold"])
        )

        if answer.startswith("I don't have the information."):
            st.error(answer)
            outcome = answer
        elif answer == "I can only help with telecom questions.":
            st.error(answer)
            outcome = answer
        else:
            st.success(answer)
            outcome = answer

    st.session_state.history.append({
        "question": question,
        "outcome": outcome
    })

st.sidebar.title("Question history")

if not st.session_state.history:
    st.sidebar.write("No questions asked yet.")
else:
    for item in reversed(st.session_state.history):
        st.sidebar.markdown("**Question:** " + item["question"])
        st.sidebar.markdown("**Outcome:** " + item["outcome"])
        st.sidebar.divider()