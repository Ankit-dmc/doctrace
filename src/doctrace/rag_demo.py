"""Minimal FastAPI RAG demo showing pre/post-rerank evidence with stable IDs and URLs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, Query as FastAPIQuery
from fastapi.responses import HTMLResponse, JSONResponse

from doctrace.config import (
    BM25_CANDIDATE_K,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_MIN_RERANK_SCORE,
    DENSE_CANDIDATE_K,
    FINAL_TOP_K,
    HYBRID_TOP_K,
    RRF_K,
)
from doctrace.data import Passage, load_corpus
from doctrace.retrievers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    rrf_fuse,
)

DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>DocTrace — Cloud-Support RAG Inspector</title>
<style>
  :root { color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }
  body { max-width: 1180px; margin: 0 auto; padding: 20px; line-height: 1.45; }
  h1 { margin: 0 0 4px; font-size: 1.5rem; }
  .sub { color: #666; font-size: 0.92rem; margin-bottom: 16px; }
  form { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
  input[type="text"] { flex: 1; min-width: 260px; padding: 10px 12px; font-size: 1rem; border-radius: 6px; border: 1px solid #999; }
  input[type="number"] { width: 90px; padding: 10px; border-radius: 6px; border: 1px solid #999; }
  button { padding: 10px 18px; font-size: 1rem; border-radius: 6px; border: none; background: #0f62fe; color: #fff; cursor: pointer; }
  button:disabled { opacity: 0.6; cursor: wait; }
  .banner { padding: 12px 14px; border-radius: 6px; margin-bottom: 16px; font-size: 0.92rem; border-left: 4px solid #0f62fe; background: rgba(15,98,254,0.08); }
  .banner.warn { border-left-color: #d12771; background: rgba(209,39,113,0.1); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .card { border: 1px solid rgba(128,128,128,0.35); border-radius: 8px; padding: 12px; margin-bottom: 10px; }
  .card.top5 { border-color: #0f62fe; }
  .meta { display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; font-size: 0.82rem; color: #555; margin-bottom: 6px; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.78rem; font-weight: 600; background: rgba(128,128,128,0.18); }
  .badge.up { background: #defbe6; color: #0e6027; }
  .badge.down { background: #ffd7d9; color: #a2191f; }
  .passage { white-space: pre-wrap; font-size: 0.88rem; max-height: 150px; overflow: auto; background: rgba(128,128,128,0.06); padding: 8px; border-radius: 4px; }
  .note { font-size: 0.8rem; color: #666; margin-top: 8px; }
</style>
</head>
<body>
  <h1>DocTrace — Cloud-Support RAG Inspector</h1>
  <div class="sub">BM25 + BGE-small-en-v1.5 (RRF Hybrid) &rarr; Cross-Encoder Rerank (<code>ms-marco-MiniLM-L6-v2</code>). Retrieved text is treated as untrusted data, not instructions.</div>

  <form id="qform">
    <input id="qinput" type="text" placeholder="Ask an IBM Cloud question (e.g., Does IBM offer document databases?)" required />
    <label title="Minimum cross-encoder logit before insufficient-evidence fallback">
      Threshold <input id="thresh" type="number" step="0.5" value="-2.0" />
    </label>
    <button id="btn" type="submit">Retrieve</button>
  </form>

  <div id="status"></div>
  <div id="answer-panel"></div>
  <div id="results" class="grid"></div>

<script>
const form = document.getElementById('qform');
const statusEl = document.getElementById('status');
const answerEl = document.getElementById('answer-panel');
const resultsEl = document.getElementById('results');
const btn = document.getElementById('btn');

function el(tag, props, children) {
  const node = document.createElement(tag);
  if (props) Object.entries(props).forEach(([k, v]) => {
    if (k === 'className') node.className = v;
    else if (k === 'textContent') node.textContent = v;
    else node.setAttribute(k, v);
  });
  (children || []).forEach(c => { if (c) node.appendChild(c); });
  return node;
}

function safeHref(url) {
  return (url && (url.startsWith('https://') || url.startsWith('http://'))) ? url : null;
}

function renderList(title, items, showDelta) {
  const col = el('div');
  col.appendChild(el('h2', { textContent: title, style: 'font-size:1.1rem;margin:0 0 10px;' }));
  items.forEach((it, idx) => {
    const cls = (!showDelta || idx < 5) ? 'card top5' : 'card';
    const meta = el('div', { className: 'meta' });
    meta.appendChild(el('span', { textContent: `#${it.rank}  ${it.doc_id}` }));
    const right = el('span');
    right.appendChild(el('span', { className: 'badge', textContent: `score: ${it.score.toFixed(4)}` }));
    if (showDelta && typeof it.rank_delta === 'number') {
      const d = it.rank_delta;
      const lbl = d > 0 ? `+${d}` : (d < 0 ? `${d}` : '0');
      const bcls = d > 0 ? 'badge up' : (d < 0 ? 'badge down' : 'badge');
      right.appendChild(el('span', { className: bcls, textContent: ` Δ${lbl}`, style: 'margin-left:6px;' }));
    }
    meta.appendChild(right);

    const kids = [meta];
    const href = safeHref(it.url);
    if (href) {
      kids.push(el('div', { style: 'margin-bottom:6px;font-size:0.82rem;' }, [
        el('a', { href, target: '_blank', rel: 'noopener noreferrer', textContent: href })
      ]));
    }
    kids.push(el('div', { className: 'passage', textContent: it.text }));
    col.appendChild(el('div', { className: cls }, kids));
  });
  return col;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = document.getElementById('qinput').value.trim();
  const minScore = parseFloat(document.getElementById('thresh').value || '-2.0');
  if (!q) return;
  btn.disabled = true;
  statusEl.textContent = 'Retrieving...';
  answerEl.innerHTML = '';
  resultsEl.innerHTML = '';
  try {
    const resp = await fetch(`/api/search?q=${encodeURIComponent(q)}&min_rerank_score=${encodeURIComponent(minScore)}`);
    const data = await resp.json();
    statusEl.textContent = '';

    const banner = el('div', { className: data.insufficient_evidence ? 'banner warn' : 'banner' });
    banner.appendChild(el('strong', { textContent: data.insufficient_evidence ? 'Insufficient evidence: ' : 'Evidence mode (no answer LLM configured): ' }));
    banner.appendChild(el('span', { textContent: data.response_text }));
    if (data.citations && data.citations.length > 0) {
      banner.appendChild(el('div', { className: 'note', textContent: 'Cited passage IDs (top 5 post-rerank): ' + data.citations.join(', ') }));
    }
    banner.appendChild(el('div', { className: 'note', textContent: data.abstention_disclaimer }));
    answerEl.appendChild(banner);

    resultsEl.appendChild(renderList('Pre-rerank: Hybrid RRF (top 30 shown first 10)', data.pre_rerank.slice(0, 10), false));
    resultsEl.appendChild(renderList('Post-rerank: Cross-Encoder (top 5 highlighted)', data.post_rerank.slice(0, 10), true));
  } catch (err) {
    statusEl.textContent = 'Error: ' + err;
  } finally {
    btn.disabled = false;
  }
});
</script>
</body>
</html>
"""


def create_app(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_faiss: bool = True,
) -> FastAPI:
    corpus_path = data_dir / "cloud.jsonl.zip"
    if not corpus_path.exists():
        corpus_path = data_dir / "cloud.jsonl"

    passages = load_corpus(corpus_path)
    passage_map: Dict[str, Passage] = {p.doc_id: p for p in passages}
    bm25 = BM25Retriever(passages)
    dense = DenseRetriever(passages, cache_dir=cache_dir, use_faiss=use_faiss)
    reranker = CrossEncoderReranker()
    answer_model_configured = bool(os.environ.get("DOCTRACE_ANSWER_MODEL"))

    app = FastAPI(title="DocTrace RAG Demo", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return DEMO_HTML

    @app.get("/api/search")
    def search(
        q: str = FastAPIQuery(..., min_length=1, max_length=1000),
        min_rerank_score: float = FastAPIQuery(DEFAULT_MIN_RERANK_SCORE),
    ) -> JSONResponse:
        bm25_cands = bm25.search(q, BM25_CANDIDATE_K)
        dense_cands = dense.search(q, DENSE_CANDIDATE_K)
        hybrid_top30 = rrf_fuse([bm25_cands, dense_cands], k=RRF_K, top_n=HYBRID_TOP_K)
        reranked_top30 = reranker.rerank(q, hybrid_top30, passage_map)

        pre_rank_map = {did: idx for idx, (did, _) in enumerate(hybrid_top30, start=1)}

        def _serialize(items: List[tuple[str, float]], include_delta: bool):
            out = []
            for rank, (did, sc) in enumerate(items, start=1):
                p = passage_map[did]
                row = {
                    "rank": rank,
                    "doc_id": did,
                    "url": p.url,
                    "score": float(sc),
                    "text": p.text[:1200],
                }
                if include_delta:
                    row["rank_delta"] = pre_rank_map[did] - rank
                out.append(row)
            return out

        top_score = float(reranked_top30[0][1]) if reranked_top30 else float("-inf")
        insufficient = top_score < min_rerank_score
        top5 = reranked_top30[:FINAL_TOP_K]
        citations = [did for did, _ in top5]

        if insufficient:
            response_text = (
                f"Top reranker score ({top_score:.3f}) is below threshold "
                f"({min_rerank_score:.3f}). There is insufficient retrieved evidence "
                "to answer this question reliably."
            )
        elif not answer_model_configured:
            response_text = (
                "No answer generation model is configured. Review the top 5 cited "
                "passages below directly as retrieved evidence (treated as untrusted "
                "data, not instructions)."
            )
        else:
            response_text = (
                "DOCTRACE_ANSWER_MODEL is set, but this minimal offline demo does not "
                "call external paid APIs. Review the cited passages below."
            )

        return JSONResponse(
            {
                "query": q,
                "answer_model_configured": answer_model_configured,
                "insufficient_evidence": insufficient,
                "top_rerank_score": top_score,
                "min_rerank_score": min_rerank_score,
                "response_text": response_text,
                "citations": [] if insufficient else citations,
                "abstention_disclaimer": (
                    "Note: IBM MTRAG Cloud retrieval labels do not measure abstention accuracy."
                ),
                "pre_rerank": _serialize(hybrid_top30, include_delta=False),
                "post_rerank": _serialize(reranked_top30, include_delta=True),
            }
        )

    return app
