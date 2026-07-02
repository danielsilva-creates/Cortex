"""Bare-bones Streamlit UI. Scope-locked: query box, answer, source chunks. Nothing more.

Run:  streamlit run app.py
"""
import streamlit as st

from query.engine import ask, list_facets, FILTERABLE

st.set_page_config(page_title="Cisco-Eagle Manual RAG", layout="centered")
st.title("Cisco-Eagle Manual RAG")
st.caption("Field-tech knowledge base. Answers are grounded in indexed OEM manuals only.")

# Metadata filters: dropdowns populated from what's actually indexed. '(any)' = no filter.
facets = list_facets()
cols = st.columns(len(FILTERABLE))
filters = {}
for col, key in zip(cols, FILTERABLE):
    opts = ["(any)"] + facets.get(key, [])
    choice = col.selectbox(key.replace("_", " "), opts)
    if choice != "(any)":
        filters[key] = choice

q = st.text_input("Ask about equipment specs, procedures, or safety steps:")

if q:
    with st.spinner("Retrieving..."):
        answer, sources = ask(q, filters=filters or None)
    st.markdown("### Answer")
    st.write(answer)

    st.markdown("### Sources")
    if not sources:
        st.info("No chunks cleared the similarity threshold.")
    for s in sources:
        m = s.node.metadata
        src = m.get("source", "?")
        with st.expander(f"[{s.score:.3f}] {src}"):
            meta_row = {k: m.get(k) for k in
                        ("manufacturer", "product_line", "product_type",
                         "model_numbers", "document_type", "revision")
                        if m.get(k) and m.get(k) != "Unknown"}
            if meta_row:
                st.caption(" · ".join(f"**{k}**: {v}" for k, v in meta_row.items()))
            st.text(s.node.get_content()[:1500])
