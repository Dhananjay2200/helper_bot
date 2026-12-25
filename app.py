"""Streamlit interface for the Help Centre Answer Bot. Run: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from bot import ROOT, HelpCentre, load_articles

ARTICLES = ROOT / "data" / "articles"
EXAMPLES = [
    "How much is the 300 Mbps plan?",
    "Red LOS light is blinking. What do I do?",
    "What would Max with a static IP cost per month?",
    "Do you support IPv6?",
]

st.set_page_config(page_title="Help Centre Answer Bot", page_icon="💬")


@st.cache_resource
def get_bot(directory: Path) -> HelpCentre:
    return HelpCentre(load_articles(directory))


def show_answer(bot: HelpCentre, question: str) -> None:
    result = bot.answer(question)
    if result.answered:
        st.write(result.text)
    else:
        st.warning(result.text)
    for aid in result.sources:
        article = bot.active[aid]
        with st.expander(f"Source {aid}: {article.title} (updated {article.updated})"):
            st.markdown(article.body)
    if not result.sources:
        related = [a for a, score in bot.retrieve(question, 3) if score > 0]
        if related:
            st.caption("Possibly related, but not used as an answer: "
                       + ", ".join(f"{a.id} {a.title}" for a in related))


try:
    bot = get_bot(ARTICLES)
except (OSError, ValueError) as error:
    st.error(f"Could not load articles from data/articles: {error}")
    st.stop()

st.title("Help Centre Answer Bot")
st.caption("Answers come only from help-centre articles and cite their source.")
ask_tab, batch_tab, library_tab = st.tabs(["Ask", "Answer a CSV", "Articles"])

with ask_tab:
    history = st.session_state.setdefault("history", [])
    picked = st.pills("Try one", EXAMPLES, key="example")
    with st.form("ask", clear_on_submit=True):
        typed = st.text_input("Your question")
        sent = st.form_submit_button("Ask", type="primary")
    if sent and typed.strip():
        history.append(typed.strip())
    elif picked and picked != st.session_state.get("last_example"):
        history.append(picked)
    st.session_state["last_example"] = picked
    for question in reversed(history):
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            show_answer(bot, question)
    if history and st.button("Clear history"):
        history.clear()
        st.rerun()

with batch_tab:
    upload = st.file_uploader("CSV with id and question columns", type="csv")
    if upload:
        try:
            frame = pd.read_csv(upload, dtype=str, keep_default_na=False,
                                encoding="utf-8-sig")
        except (ValueError, UnicodeError) as error:
            st.error(f"Could not read this file: {error}")
        else:
            if not {"id", "question"}.issubset(frame.columns):
                st.error("The file needs columns named id and question.")
            else:
                results = [bot.answer(q) for q in frame["question"]]
                output = pd.DataFrame({
                    "id": frame["id"],
                    "answer": [r.text for r in results],
                    "article_ids": [";".join(r.sources) for r in results],
                })
                done = sum(r.answered for r in results)
                left, right = st.columns(2)
                left.metric("Answered", done)
                right.metric("Not fully answered", len(results) - done)
                st.dataframe(output, hide_index=True)
                st.download_button("Download answers.csv",
                                   output.to_csv(index=False), "answers.csv", "text/csv")

with library_tab:
    search = st.text_input("Filter articles by word").casefold().strip()
    matches = [a for a in bot.all.values()
               if search in f"{a.id} {a.title} {a.body}".casefold()]
    st.caption(f"{len(matches)} of {len(bot.all)} articles")
    for article in matches:
        replaced = "" if article.id in bot.active else f" (replaced by {bot.resolve(article.id)})"
        with st.expander(f"{article.id}: {article.title}{replaced}"):
            st.caption(f"Updated {article.updated}")
            st.markdown(article.body)
