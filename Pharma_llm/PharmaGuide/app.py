"""PharmaGuide — Streamlit UI."""
import pandas as pd
import streamlit as st

from pharmaguide import PharmaGuide
from pharmaguide.config import SUPPORTED_EXTENSIONS
from pharmaguide.evaluate import run_evaluation

st.set_page_config(page_title="PharmaGuide", page_icon="💊", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.hero {background: linear-gradient(135deg,#0f766e 0%,#1e3a8a 100%); padding: 22px 28px; border-radius: 16px;
       margin-bottom: 18px; border: 1px solid rgba(255,255,255,.12);}
.hero h1 {margin: 0; font-size: 2rem; color: #fff;}
.hero p {margin: 4px 0 0; color: #cbd5e1;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; margin-right:6px;
       background:#134e4a; color:#99f6e4; border:1px solid #2dd4bf55;}
.pill.warn {background:#422006; color:#fde68a; border-color:#f59e0b55;}
.src {border-left: 3px solid #2dd4bf; padding: 6px 12px; margin: 6px 0; background:#0f172a; border-radius: 0 8px 8px 0;}
.disclaimer {font-size:.8rem; color:#94a3b8;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models and index…")
def get_app() -> PharmaGuide:
    app = PharmaGuide()
    if not app.documents():
        app.ingest_samples()
    return app


app = get_app()

st.markdown("""<div class="hero"><h1>💊 PharmaGuide</h1>
<p>Evidence-based pharmacy knowledge assistant — answers grounded in your documents, with citations.</p></div>""",
            unsafe_allow_html=True)


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"<div class='src'><b>[{s['id']}] {s['source']}</b> — {s['location']}</div>",
                        unsafe_allow_html=True)
            st.caption(s["snippet"])


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Knowledge base")
    llm_pill = "<span class='pill'>Gemini LLM</span>" if app.llm.available else \
        "<span class='pill warn'>Extractive mode (no API key)</span>"
    emb_pill = "<span class='pill'>Semantic embeddings</span>" if app.embedder.is_semantic else \
        "<span class='pill warn'>Hashing embeddings</span>"
    st.markdown(llm_pill + emb_pill, unsafe_allow_html=True)

    files = st.file_uploader("Upload pharmacy documents", accept_multiple_files=True,
                             type=[e.strip(".") for e in SUPPORTED_EXTENSIONS])
    if st.button("➕ Index uploaded files", disabled=not files, use_container_width=True):
        for f in files:
            with st.spinner(f"Indexing {f.name}…"):
                n = app.ingest(app.save_upload(f.name, f.getvalue()))
            st.success(f"{f.name}: {n} chunks")
    if st.button("📦 Reload sample documents", use_container_width=True):
        app.ingest_samples()
        st.success("Sample documents indexed")

    st.subheader("Indexed documents")
    docs = app.documents()
    if not docs:
        st.info("Nothing indexed yet.")
    for name, n in docs.items():
        c1, c2 = st.columns([4, 1])
        c1.caption(f"{name} · {n} chunks")
        if c2.button("🗑", key=f"del-{name}"):
            app.remove_document(name)
            st.rerun()

    app.top_k = st.slider("Passages retrieved (top-k)", 2, 10, app.top_k)
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown("<p class='disclaimer'>Educational use only. Not medical advice: no diagnosis, individual "
                "dosing or treatment decisions.</p>", unsafe_allow_html=True)

# ------------------------------------------------------------------ tabs
tab_chat, tab_profile, tab_compare, tab_eval = st.tabs(
    ["💬 Ask", "💊 Drug profile", "⚖️ Compare", "📊 Evaluation"])

with tab_chat:
    st.session_state.setdefault("messages", [])
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            render_sources(m.get("sources"))

    if prompt := st.chat_input("Ask about a medicine, e.g. “What is metformin used for?”"):
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents…"):
                res = app.ask(prompt, history=history)
            if res["warning"]:
                st.warning(res["warning"])
            st.markdown(res["answer"])
            if res["standalone"] != res["question"]:
                st.caption(f"Interpreted as: {res['standalone']}")
            render_sources(res["sources"])
        st.session_state.messages.append({"role": "assistant", "content": res["answer"], "sources": res["sources"]})

with tab_profile:
    titles = app.known_titles()
    drug = st.selectbox("Choose a documented drug", titles) if titles else None
    custom = st.text_input("…or type a drug name", "")
    if st.button("Generate profile"):
        name = custom.strip() or drug
        if name:
            with st.spinner("Building profile…"):
                res = app.drug_profile(name)
            st.markdown(res["answer"])
            render_sources(res["sources"])

with tab_compare:
    titles = app.known_titles()
    c1, c2 = st.columns(2)
    a = c1.text_input("Drug A", titles[0] if titles else "")
    b = c2.text_input("Drug B", titles[1] if len(titles) > 1 else "")
    if st.button("Compare") and a.strip() and b.strip():
        with st.spinner("Retrieving evidence for both drugs…"):
            res = app.compare(a.strip(), b.strip())
        st.markdown(res["answer"])
        render_sources(res["sources"])

with tab_eval:
    st.write("Runs the question set in `eval/eval_set.json`: retrieval hit@k and MRR, keyword recall, "
             "faithfulness, and whether the app correctly abstains on unanswerable questions.")
    if st.button("▶️ Run evaluation"):
        with st.spinner("Evaluating…"):
            out = run_evaluation(app, k=app.top_k)
        cols = st.columns(4)
        s = out["summary"]
        cols[0].metric(f"Hit@{app.top_k}", s[f"hit@{app.top_k}"])
        cols[1].metric("MRR", s["MRR"])
        cols[2].metric("Faithfulness", s["faithfulness"])
        cols[3].metric("Abstention acc.", s["abstention_accuracy"])
        st.dataframe(pd.DataFrame(out["rows"]), use_container_width=True)
