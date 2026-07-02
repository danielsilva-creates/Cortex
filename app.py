"""Bare-bones Streamlit UI. Scope-locked: query box, answer, source chunks. Nothing more.

Run:  streamlit run app.py
"""
import streamlit as st

from query.engine import ask

st.set_page_config(page_title="Cisco-Eagle Manual RAG", layout="centered")
st.title("Cisco-Eagle Manual RAG")
st.caption("Field-tech knowledge base. Answers are grounded in indexed OEM manuals only.")

q = st.text_input("Ask about equipment specs, procedures, or safety steps:")

if q:
    with st.spinner("Retrieving..."):
        answer, sources = ask(q)
    st.markdown("### Answer")
    st.write(answer)

    st.markdown("### Sources")
    if not sources:
        st.info("No chunks cleared the similarity threshold.")
    for s in sources:
        src = s.node.metadata.get("source", "?")
        with st.expander(f"[{s.score:.3f}] {src}"):
            st.text(s.node.get_content()[:1500])
