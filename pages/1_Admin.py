"""Admin page: upload manuals into data/raw/ and trigger a re-index.

Shells out to `python -m ingest.build_index` (same entrypoint as scripts/reindex.sh)
so the long-running embed/index job doesn't block Streamlit's single-threaded rerun loop.
"""
import hmac
import subprocess
import sys

import streamlit as st

import config
import query.engine as engine

st.set_page_config(page_title="Admin - Cisco-Eagle Manual RAG", layout="wide")
st.title("Admin: Manage Indexed Manuals")

if not config.ADMIN_PASSWORD:
    st.error("Admin page is locked: set ADMIN_PASSWORD in .env to enable access.")
    st.stop()

st.session_state.setdefault("admin_authenticated", False)
if not st.session_state.admin_authenticated:
    pw = st.text_input("Password", type="password")
    if st.button("Log in"):
        if hmac.compare_digest(pw, config.ADMIN_PASSWORD):
            st.session_state.admin_authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()

st.markdown("### Upload manuals")
uploads = st.file_uploader("Add PDFs to data/raw/", accept_multiple_files=True, type="pdf")
if uploads:
    for f in uploads:
        (config.RAW_DIR / f.name).write_bytes(f.getvalue())
    st.success(f"Saved {len(uploads)} file(s) to {config.RAW_DIR}")

st.markdown("### Currently indexed")
sources = engine.list_sources()
if sources:
    for s in sources:
        st.write(f"- {s}")
else:
    st.info("Nothing indexed yet.")

st.markdown("### Rebuild index")
full_rebuild = st.checkbox(
    "Full rebuild (required after changing embedding model or chunk size in config.py)"
)
label = "Rebuild index (full)" if full_rebuild else "Sync index (incremental)"
if st.button(label):
    cmd = [sys.executable, "-u", "-m", "ingest.build_index"]
    if full_rebuild:
        cmd.append("--full")
    with st.status("Running ingestion pipeline...", expanded=True) as status:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines = []
        for line in proc.stdout:
            lines.append(line.rstrip())
            st.code("\n".join(lines))
        proc.wait()

        if proc.returncode == 0:
            engine._index.cache_clear()
            status.update(label="Sync complete." if not full_rebuild else "Rebuild complete.",
                          state="complete")
        else:
            status.update(label="Sync failed." if not full_rebuild else "Rebuild failed.",
                          state="error")
