"""PharmaGuide — Gradio UI with a pharmacy-themed style.

Drop this file in the project root (next to app.py) and run:

    pip install gradio
    python gradio_app.py

It reuses the existing `pharmaguide` package; nothing else needs to change.
"""
import html
import inspect

import gradio as gr
import pandas as pd

from pharmaguide import PharmaGuide
from pharmaguide.config import SUPPORTED_EXTENSIONS
from pharmaguide.evaluate import run_evaluation

# --------------------------------------------------------------------------- backend
app = PharmaGuide()
if not app.documents():
    app.ingest_samples()

# --------------------------------------------------------------------------- style
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    secondary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#07131a",
    body_text_color="#e6f4f1",
    block_background_fill="#0d1f29",
    block_border_color="#17414a",
    block_border_width="1px",
    block_label_background_fill="#0d1f29",
    block_title_text_color="#7ee8d4",
    input_background_fill="#0a1a22",
    input_border_color="#1d4d57",
    input_border_color_focus="#2dd4bf",
    button_primary_background_fill="linear-gradient(135deg,#14b8a6,#059669)",
    button_primary_background_fill_hover="linear-gradient(135deg,#2dd4bf,#10b981)",
    button_primary_text_color="#032a24",
    button_secondary_background_fill="#12303a",
    button_secondary_text_color="#bff5ea",
    button_secondary_border_color="#1d4d57",
)

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto;}
footer {display: none !important;}

/* ---------- hero ---------- */
#hero {
  position: relative; overflow: hidden; padding: 26px 30px; margin-bottom: 14px;
  border-radius: 20px; border: 1px solid #1d5a60;
  background:
    radial-gradient(circle at 92% 20%, rgba(45,212,191,.28), transparent 38%),
    radial-gradient(circle at 5% 110%, rgba(16,185,129,.25), transparent 40%),
    linear-gradient(135deg, #0b2a33 0%, #0a1f2b 60%, #08161f 100%);
}
#hero .rx {
  position: absolute; right: 26px; top: -6px; font-size: 7.5rem; font-weight: 800;
  color: rgba(126,232,212,.10); font-family: Georgia, serif; user-select: none;
}
#hero .row {display: flex; align-items: center; gap: 16px;}
#hero .cross {
  width: 54px; height: 54px; border-radius: 14px; display: grid; place-items: center;
  background: linear-gradient(135deg,#14b8a6,#059669); box-shadow: 0 6px 24px rgba(20,184,166,.35);
}
#hero .cross span {position: relative; width: 26px; height: 26px; display: block;}
#hero .cross span::before, #hero .cross span::after {
  content: ""; position: absolute; background: #eafffa; border-radius: 3px;
}
#hero .cross span::before {left: 10px; top: 0; width: 6px; height: 26px;}
#hero .cross span::after  {left: 0; top: 10px; width: 26px; height: 6px;}
#hero h1 {margin: 0; font-size: 2rem; letter-spacing: -.5px; color: #f2fffc;}
#hero h1 em {font-style: normal; color: #5eead4;}
#hero p {margin: 4px 0 0; color: #9cc9c3; font-size: .98rem;}
.badges {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}
.badge {
  padding: 4px 12px; border-radius: 999px; font-size: .76rem; font-weight: 600;
  background: rgba(20,184,166,.12); color: #7ee8d4; border: 1px solid rgba(45,212,191,.35);
}
.badge.warn {background: rgba(245,158,11,.12); color: #fcd34d; border-color: rgba(245,158,11,.4);}

/* ---------- tabs ---------- */
.tab-nav button, button[role="tab"] {font-weight: 600 !important; color: #8fbdb6 !important;}
.tab-nav button.selected, button[role="tab"][aria-selected="true"] {
  color: #5eead4 !important; border-color: #2dd4bf !important;
}

/* ---------- chat ---------- */
#chat {border-radius: 18px; background: #091821;}
#chat .message {line-height: 1.55;}
#chat details {
  margin-top: 10px; padding: 8px 12px; border-radius: 10px;
  background: #0a1d26; border: 1px dashed #1d5a60;
}
#chat summary {cursor: pointer; color: #5eead4; font-weight: 600; font-size: .86rem;}
.src {border-left: 3px solid #2dd4bf; padding: 4px 10px; margin: 8px 0; background: #0c242e;
      border-radius: 0 8px 8px 0; font-size: .84rem;}
.src b {color: #7ee8d4;}
.src small {color: #8fb8b2; display: block; margin-top: 3px;}

/* ---------- cards ---------- */
.rx-card {
  padding: 16px 18px; border-radius: 16px; border: 1px solid #17414a; background: #0d1f29;
}
.label-pill {
  display: inline-block; padding: 2px 10px; border-radius: 6px; font-size: .72rem; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase; color: #032a24; background: #5eead4;
}
.disclaimer {
  margin-top: 12px; padding: 10px 14px; border-radius: 12px; font-size: .8rem; color: #fcd9a0;
  background: rgba(245,158,11,.08); border: 1px solid rgba(245,158,11,.3);
}
table {border-collapse: collapse; width: 100%;}
th {background: #0f3a40 !important; color: #7ee8d4 !important;}
td, th {border: 1px solid #1d4d57 !important; padding: 8px 10px !important; vertical-align: top;}
"""

HERO = """
<div id="hero">
  <div class="rx">&#8478;</div>
  <div class="row">
    <div class="cross"><span></span></div>
    <div>
      <h1>Pharma<em>Guide</em></h1>
      <p>Evidence-based pharmacy knowledge assistant &mdash; answers grounded in your documents, with citations.</p>
    </div>
  </div>
  <div class="badges">{badges}</div>
</div>
"""

DISCLAIMER = (
    "<div class='disclaimer'>&#9877;&#65039; <b>Educational use only.</b> PharmaGuide does not diagnose, "
    "recommend individual doses, or make treatment decisions. Consult a pharmacist or prescriber.</div>"
)

EXAMPLES = [
    "What is metformin used for?",
    "What are the common side effects of metformin?",
    "What is the mechanism of action of atorvastatin?",
    "Why should ibuprofen be used cautiously in kidney disease?",
    "Which adverse effect of lisinopril is caused by bradykinin?",
]


# --------------------------------------------------------------------------- helpers
def badges_html() -> str:
    llm = "<span class='badge'>Gemini LLM</span>" if app.llm.available else \
        "<span class='badge warn'>Extractive mode (no API key)</span>"
    emb = "<span class='badge'>Semantic embeddings</span>" if app.embedder.is_semantic else \
        "<span class='badge warn'>Hashing embeddings</span>"
    n = len(app.documents())
    return llm + emb + f"<span class='badge'>{n} document(s) indexed</span><span class='badge'>Hybrid search + RRF</span>"


def sources_html(sources, collapsible=True) -> str:
    if not sources:
        return ""
    items = "".join(
        f"<div class='src'><b>[{s['id']}] {html.escape(s['source'])}</b> &mdash; {html.escape(s['location'])}"
        f"<small>{html.escape(s['snippet'][:420])}{'…' if len(s['snippet']) > 420 else ''}</small></div>"
        for s in sources)
    if not collapsible:
        return items
    return f"<details><summary>📚 Sources ({len(sources)})</summary>{items}</details>"


def docs_table() -> pd.DataFrame:
    return pd.DataFrame([{"Document": k, "Chunks": v} for k, v in app.documents().items()],
                        columns=["Document", "Chunks"])


# --------------------------------------------------------------------------- handlers
def chat_fn(message, history):
    history = history or []
    prior = [{"role": m["role"], "content": _plain(m["content"])} for m in history]
    res = app.ask(message, history=prior)
    text = res["answer"]
    if res["standalone"] != res["question"]:
        text += f"\n\n<sub>Interpreted as: <i>{html.escape(res['standalone'])}</i></sub>"
    if res.get("warning"):
        text = f"⚠️ {res['warning']}\n\n" + text
    text += "\n\n" + sources_html(res["sources"])
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": text}]
    return history, ""


def _plain(content) -> str:
    if isinstance(content, list):  # gradio may hand back structured content
        content = " ".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)
    return str(content).split("<details>")[0].strip()


def profile_fn(selected, typed):
    name = (typed or "").strip() or selected
    if not name:
        return "Choose or type a drug name.", ""
    res = app.drug_profile(name)
    return res["answer"], sources_html(res["sources"], collapsible=False)


def compare_fn(a, b):
    if not (a or "").strip() or not (b or "").strip():
        return "Enter two drug names.", ""
    res = app.compare(a.strip(), b.strip())
    return res["answer"], sources_html(res["sources"], collapsible=False)


def upload_fn(files):
    if not files:
        return docs_table(), "No files selected.", gr.update(value=HERO.format(badges=badges_html()))
    msgs = []
    for f in files:
        path = f if isinstance(f, str) else f.name
        try:
            n = app.ingest(path)
            msgs.append(f"✅ {path.split('/')[-1].split(chr(92))[-1]} — {n} chunks")
        except Exception as exc:
            msgs.append(f"❌ {path}: {exc}")
    return docs_table(), "\n".join(msgs), gr.update(value=HERO.format(badges=badges_html()))


def samples_fn():
    app.ingest_samples()
    return docs_table(), "✅ Sample documents indexed.", gr.update(value=HERO.format(badges=badges_html()))


def remove_fn(name):
    if name:
        app.remove_document(name)
    return docs_table(), gr.update(choices=list(app.documents()), value=None), \
        gr.update(value=HERO.format(badges=badges_html()))


def eval_fn(k):
    out = run_evaluation(app, k=int(k))
    s = out["summary"]
    cards = "".join(
        f"<div class='rx-card' style='flex:1;min-width:150px'><span class='label-pill'>{lbl}</span>"
        f"<div style='font-size:1.8rem;font-weight:700;color:#5eead4;margin-top:8px'>{s.get(key)}</div></div>"
        for lbl, key in [(f"Hit@{int(k)}", f"hit@{int(k)}"), ("MRR", "MRR"), ("Keyword recall", "keyword_recall"),
                         ("Faithfulness", "faithfulness"), ("Abstention", "abstention_accuracy")])
    return f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{cards}</div>", pd.DataFrame(out["rows"])


# --------------------------------------------------------------------------- layout
_block_kwargs = {"title": "PharmaGuide"}
_launch_kwargs = {}
if "css" in inspect.signature(gr.Blocks.__init__).parameters:
    _block_kwargs.update(css=CSS, theme=THEME)
else:  # Gradio 6+: styling is passed to launch()
    _launch_kwargs.update(css=CSS, theme=THEME)

with gr.Blocks(**_block_kwargs) as demo:
    hero = gr.HTML(HERO.format(badges=badges_html()))

    with gr.Tabs():
        # ---- Ask
        with gr.Tab("💬 Ask"):
            try:
                chatbot = gr.Chatbot(elem_id="chat", height=470, type="messages",
                                     label="PharmaGuide", show_label=False)
            except TypeError:  # newer Gradio: messages format is the only format
                chatbot = gr.Chatbot(elem_id="chat", height=470, label="PharmaGuide", show_label=False)
            with gr.Row():
                msg = gr.Textbox(placeholder="Ask about a medicine, e.g. “What is metformin used for?”",
                                 show_label=False, scale=8, container=False, autofocus=True)
                send = gr.Button("Send ➤", variant="primary", scale=1)
            gr.Examples(EXAMPLES, inputs=msg, label="Try a question")
            clear = gr.Button("🧹 Clear chat", size="sm")
            send.click(chat_fn, [msg, chatbot], [chatbot, msg])
            msg.submit(chat_fn, [msg, chatbot], [chatbot, msg])
            clear.click(lambda: [], None, chatbot)

        # ---- Drug profile
        with gr.Tab("💊 Drug profile"):
            with gr.Row():
                sel = gr.Dropdown(app.known_titles(), label="Documented drug", scale=2)
                typed = gr.Textbox(label="…or type a drug name", scale=2)
                go_p = gr.Button("Generate profile", variant="primary", scale=1)
            prof_out = gr.Markdown(elem_classes="rx-card")
            prof_src = gr.HTML()
            go_p.click(profile_fn, [sel, typed], [prof_out, prof_src])

        # ---- Compare
        with gr.Tab("⚖️ Compare"):
            titles = app.known_titles()
            with gr.Row():
                a = gr.Textbox(label="Drug A", value=titles[0] if titles else "")
                b = gr.Textbox(label="Drug B", value=titles[1] if len(titles) > 1 else "")
                go_c = gr.Button("Compare", variant="primary")
            cmp_out = gr.Markdown(elem_classes="rx-card")
            cmp_src = gr.HTML()
            go_c.click(compare_fn, [a, b], [cmp_out, cmp_src])

        # ---- Library
        with gr.Tab("🗄️ Library"):
            up = gr.File(label="Upload pharmacy documents", file_count="multiple",
                         file_types=sorted(SUPPORTED_EXTENSIONS))
            with gr.Row():
                add = gr.Button("➕ Index uploaded files", variant="primary")
                samples = gr.Button("📦 Reload sample documents")
            status = gr.Markdown()
            table = gr.Dataframe(docs_table(), interactive=False, label="Indexed documents")
            with gr.Row():
                rm_name = gr.Dropdown(list(app.documents()), label="Remove a document", scale=3)
                rm = gr.Button("🗑 Remove", scale=1)
            add.click(upload_fn, up, [table, status, hero])
            samples.click(samples_fn, None, [table, status, hero])
            rm.click(remove_fn, rm_name, [table, rm_name, hero])

        # ---- Evaluation
        with gr.Tab("📊 Evaluation"):
            gr.Markdown("Runs `eval/eval_set.json`: retrieval hit@k and MRR, keyword recall, faithfulness, "
                        "and whether the app correctly abstains on unanswerable questions.")
            with gr.Row():
                k = gr.Slider(2, 10, value=5, step=1, label="Top-k", scale=3)
                run = gr.Button("▶️ Run evaluation", variant="primary", scale=1)
            ev_cards = gr.HTML()
            ev_rows = gr.Dataframe(label="Per-question results", interactive=False)
            run.click(eval_fn, k, [ev_cards, ev_rows])

    gr.HTML(DISCLAIMER)

if __name__ == "__main__":
    demo.launch(**_launch_kwargs)
