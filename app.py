"""Streamlit UI: sidebar manual filters, streaming chat, source panel.

Run:  streamlit run app.py
"""
import streamlit as st

from query.engine import ask_stream, list_facets, FILTERABLE

st.set_page_config(page_title="Cisco-Eagle Manual RAG", layout="wide")
st.title("Cisco-Eagle Manual RAG")
st.caption("Field-tech knowledge base. Answers are grounded in indexed OEM manuals only.")

# Metadata filters: dropdowns populated from what's actually indexed. '(any)' = no filter.
with st.sidebar:
    st.header("Filters")
    facets = list_facets()
    filters = {}
    for key in FILTERABLE:
        opts = ["(any)"] + facets.get(key, [])
        choice = st.selectbox(key.replace("_", " "), opts)
        if choice != "(any)":
            filters[key] = choice

st.session_state.setdefault("messages", [])
st.session_state.setdefault("selected_source", None)  # (message_index, source_index)

_META_KEYS = ("manufacturer", "product_line", "product_type", "model_numbers",
              "document_type", "revision")


def _chip_label(m: dict, score: float, idx: int) -> str:
    return f"S{idx + 1} [{score:.2f}]"


def _chip_help(m: dict, score: float) -> str:
    return f"[{score:.2f}] {m.get('source', '?')}"


main_col, side_col = st.columns([3, 2])

with main_col:
    for msg_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            sources = msg.get("sources")
            if sources:
                chip_cols = st.columns(len(sources))
                for src_idx, (col, s) in enumerate(zip(chip_cols, sources)):
                    m = s.node.metadata
                    label = _chip_label(m, s.score, src_idx)
                    if col.button(label, key=f"chip-{msg_idx}-{src_idx}",
                                  help=_chip_help(m, s.score)):
                        st.session_state.selected_source = (msg_idx, src_idx)
                        st.rerun()

    if q := st.chat_input("Ask about equipment specs, procedures, or safety steps:"):
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.write(q)

        with st.chat_message("assistant"):
            response_gen, sources = ask_stream(q, filters=filters or None)
            answer = st.write_stream(response_gen)
            msg_idx = len(st.session_state.messages)
            if sources:
                chip_cols = st.columns(len(sources))
                for src_idx, (col, s) in enumerate(zip(chip_cols, sources)):
                    m = s.node.metadata
                    label = _chip_label(m, s.score, src_idx)
                    if col.button(label, key=f"chip-{msg_idx}-{src_idx}",
                                  help=_chip_help(m, s.score)):
                        st.session_state.selected_source = (msg_idx, src_idx)
                        st.rerun()

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        if sources and st.session_state.selected_source is None:
            st.session_state.selected_source = (msg_idx, 0)

with side_col:
    st.markdown("### Source")
    sel = st.session_state.selected_source
    if sel is None:
        st.info("No chunks cleared the similarity threshold." if st.session_state.messages
                 else "Ask a question, then click a source chip to inspect it here.")
    else:
        msg_idx, src_idx = sel
        sources = st.session_state.messages[msg_idx].get("sources") or []
        if src_idx >= len(sources):
            st.info("Source no longer available.")
        else:
            s = sources[src_idx]
            m = s.node.metadata
            st.caption(f"[{s.score:.3f}] {m.get('source', '?')}")
            meta_row = {k: m.get(k) for k in _META_KEYS if m.get(k) and m.get(k) != "Unknown"}
            if meta_row:
                st.caption(" · ".join(f"**{k}**: {v}" for k, v in meta_row.items()))
            st.text(s.node.get_content()[:1500])
