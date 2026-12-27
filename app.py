"""Streamlit chat UI with memory controls and a private mode."""
import os
import uuid
from contextlib import closing
from pathlib import Path

import streamlit as st

import chatbot
import embedder
import llm

DB = os.environ.get("CHAT_DB") or str(Path(__file__).with_name("runs") / "chat.db")


@st.cache_resource
def get_embedder(name):
    return embedder.Embedder(name)


st.set_page_config(page_title="Memory chatbot")
st.title("Chatbot with memory you control")
state = st.session_state
state.setdefault("session", uuid.uuid4().hex[:8])
state.setdefault("log", {})

with st.sidebar:
    user = st.text_input("User (a label, not a login)", "alice", max_chars=64)
    if st.button("New session"):
        state.session = uuid.uuid4().hex[:8]
    session = state.session
    st.caption(f"Session {session}")
    private = st.toggle("Private conversation", help="Nothing is read from or written to memory.")

if not user.strip():
    st.error("Enter a user name.")
    st.stop()

with closing(chatbot.connect(DB)) as db:
    store = chatbot.ChatStore(db, get_embedder(os.environ.get("EMBEDDING_MODEL")))
    state.setdefault("private_history", {})
    bot = chatbot.ChatBot(store, llm.OllamaLLM(), private_histories=state.private_history)
    if not private:
        # Leaving private mode discards the conversation, including what was on screen.
        state.private_history.clear()
        for old in [k for k in state.log if k[2]]:
            del state.log[old]

    key = (user, session, private)
    message = st.chat_input("Message, or: remember that ...", max_chars=chatbot.MAX_MESSAGE)
    if message:
        try:
            result = bot.send(user, session, message, private)
        except ValueError as exc:
            st.error(str(exc))
        else:
            if result.get("forgotten") or result.get("cleared"):
                state.log.clear()  # do not keep showing forgotten text
            note = ""
            if result["type"] == "chat":
                note = (f"memories used: {result['memory_ids'] or 'none'} | retrieval: "
                        f"{result['retrieval']} | prompt tokens: {result.get('input_tokens')}")
            state.log.setdefault(key, []).extend(
                [("user", message, ""), ("assistant", result["reply"], note)])

    for role, text, note in state.log.get(key, []):
        with st.chat_message(role):
            st.text(text)
            if note:
                st.caption(note)

    with st.sidebar:
        st.subheader("Saved memories")
        if private:
            st.caption("Hidden in private mode.")
        else:
            rows = store.list(user)
            if not rows:
                st.caption("None yet.")
            for memory_id, text in rows:
                left, right = st.columns([4, 1])
                left.text(f"{memory_id}. {text}")
                if right.button("Forget", key=f"forget{memory_id}"):
                    store.forget(user, memory_id)
                    state.log.clear()
                    st.rerun()
            if rows and st.checkbox("Confirm delete all") and st.button("Clear all"):
                store.clear(user)
                state.log.clear()
                st.rerun()
