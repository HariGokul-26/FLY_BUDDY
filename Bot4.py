import os
import json
import hashlib
import unicodedata
from typing import Dict, Any, Iterable, List, Tuple

import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq

# ============================ CONFIG ===================================
JSONL_FILE   = "minichangi_datas.jsonl"
COLLECTION   = "rag_demo"
CHROMA_PATH  = "chroma_db"

# One-time reset; set True to drop & rebuild the collection
RESET_DB     = False

# Chunking
CHUNK_SIZE     = 1000      # characters
CHUNK_OVERLAP  = 200       # characters

# Retrieval / LLM
TOP_K            = 4
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GEN_MODEL_NAME   = "llama-3.3-70b-versatile"
REWRITE_MODEL    = "llama-3.3-8b-instant"   # cheaper/faster for query rewrite; falls back if unavailable
TEMPERATURE      = 0.2

# Conversational memory
MEMORY_TURNS   = 3   # keep last N user+assistant pairs (6 messages total)

# Optional: Cross-encoder re-ranker (auto-disables if not available)
USE_RERANKER   = True
RERANKER_NAME  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# =======================================================================

# ----------------------------- Setup -----------------------------------
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# Try to load cross-encoder reranker (optional)
cross_encoder = None
if USE_RERANKER:
    try:
        from sentence_transformers import CrossEncoder
        cross_encoder = CrossEncoder(RERANKER_NAME)
    except Exception:
        cross_encoder = None
        USE_RERANKER = False

# Persistent Chroma
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
existing = {c.name for c in chroma_client.list_collections()}
if RESET_DB and (COLLECTION in existing):
    chroma_client.delete_collection(COLLECTION)
    existing.remove(COLLECTION)
collection = (chroma_client.get_collection(COLLECTION)
              if COLLECTION in existing else
              chroma_client.create_collection(COLLECTION))
# -----------------------------------------------------------------------

# ============================ Helpers ==================================
def normalize_text(t: str) -> str:
    # If ftfy is available, you can optionally fix mojibake here
    try:
        import ftfy
        t = ftfy.fix_text(t)
    except Exception:
        pass
    return unicodedata.normalize("NFC", t)

def flatten_json(obj: Any, prefix: str = "") -> Dict[str, str]:
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            flat.update(flatten_json(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f"{prefix}[{i}]"
            flat.update(flatten_json(v, p))
    else:
        flat[prefix] = "" if obj is None else str(obj)
    return flat

def extract_metadata(rec: Dict[str, Any]) -> Dict[str, str]:
    """Pick useful fields for filtering/display if present."""
    fields = {}
    for k in ["name", "area", "level", "loc", "categories", "cuisine", "dietary", "ophour", "mealOption", "keywords"]:
        if k in rec:
            val = rec[k]
            if isinstance(val, list):
                fields[k] = ", ".join(map(str, val))
            else:
                fields[k] = str(val)
    return fields

def record_to_text(rec: Dict[str, Any]) -> str:
    flat = flatten_json(rec)
    parts = [f"{k}: {normalize_text(flat[k])}" for k in sorted(flat.keys()) if flat[k] != ""]
    return "; ".join(parts)

def sliding_chunks(text: str, size: int, overlap: int) -> Iterable[str]:
    text = normalize_text(text or "")
    if not text:
        return
    start = 0
    n = len(text)
    step = max(1, size - overlap)
    while start < n:
        end = min(n, start + size)
        yield text[start:end]
        if end == n:
            break
        start += step

def sha1_id(*parts: str) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p.encode("utf-8"))
    return h.hexdigest()

def load_and_chunk_jsonl(jsonl_path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    line_no = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            line_no += 1
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            full_text = record_to_text(rec)
            meta_base = extract_metadata(rec)
            chunk_idx = 0
            for ch in sliding_chunks(full_text, CHUNK_SIZE, CHUNK_OVERLAP):
                chunk_idx += 1
                uid = sha1_id(str(line_no), str(chunk_idx), ch[:64])
                meta = {
                    **meta_base,
                    "source_line": line_no,
                    "chunk_index": chunk_idx,
                    "preview": ch[:150].replace("\n", " "),
                }
                items.append({"id": uid, "text": ch, "meta": meta})
    return items

def build_collection_if_needed():
    current_count = collection.count()
    if current_count > 0:
        print(f"Collection already has {current_count} items. Skipping re-embed ✅")
        return

    print("Loading and chunking JSONL data...")
    chunks = load_and_chunk_jsonl(JSONL_FILE)
    print(f"Total chunks prepared: {len(chunks)}")

    BATCH = 256
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i+BATCH]
        docs = [x["text"] for x in batch]
        ids = [x["id"] for x in batch]
        metas = [x["meta"] for x in batch]
        embs = SentenceTransformer(EMBED_MODEL_NAME).encode(docs).tolist()
        try:
            collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        except Exception:
            collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)

    print("Chunks stored in ChromaDB ✅")

# --------------------- Conversational bits ------------------------------
history: List[Dict[str, str]] = []

def rewrite_query_with_history(history: List[Dict[str, str]], query: str) -> str:
    """Turn a follow-up like 'where is it?' into a standalone question."""
    try:
        recent = history[-(2*MEMORY_TURNS):]
        convo = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in recent])
        messages = [
    {"role": "system", "content": (
        "You are a query rewriter. Rewrite user queries into standalone factual questions. "
        "Expand pronouns like 'it', 'they', 'there', 'this', 'that' into explicit references using the conversation. "
        "Keep the question clear and concise. If no rewrite is needed, return it unchanged."
    )},
    {"role": "user", "content": f"Conversation:\n{convo}\n\nUser query: {query}\n\nRewrite as a standalone:"}
]
        model = REWRITE_MODEL or GEN_MODEL_NAME
        resp = groq_client.chat.completions.create(model=model, messages=messages, temperature=0.0)
        rewritten = resp.choices[0].message.content.strip()
        if rewritten:
            return rewritten
    except Exception:
        pass
    return query

def build_prompt(history: List[Dict[str, str]], context_blocks: List[str], question: str) -> list:
    context = "\n\n---\n\n".join(context_blocks)
    history_text = "\n".join([f"{h['role'].capitalize()}: {h['content']}" for h in history[-(2*MEMORY_TURNS):]])
    system = (
    "You are Fly Buddy, a helpful and professional airport assistant. "
    "Answer strictly using the provided context. "
    "Always format answers in a clear and polite tone (use short paragraphs or bullet points when appropriate). "
    "If you don’t find relevant info in the context, do NOT guess. Instead, say:\n\n"
    "\"I'm sorry, I don’t have that specific information at the moment. "
    "For further assistance, please check the nearest airport information desk "
    "or contact our helpline at +65-XXXX-XXXX.\"\n\n"
    "Be conversational but professional in tone."
    "Never mention the answers are fetched from the context."
)

    user = (
        f"Conversation so far:\n{history_text}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def rerank_docs(query: str, docs: List[str], metas: List[dict], top_k: int) -> Tuple[List[str], List[dict]]:
    if not USE_RERANKER or cross_encoder is None or not docs:
        return docs[:top_k], metas[:top_k]
    pairs = [(query, d) for d in docs]
    try:
        scores = cross_encoder.predict(pairs)  # higher = better
        ranked = sorted(zip(docs, metas, scores), key=lambda x: x[2], reverse=True)[:top_k]
        docs_r, metas_r, _ = zip(*ranked)
        return list(docs_r), list(metas_r)
    except Exception:
        return docs[:top_k], metas[:top_k]

# --------------------------- RAG core ----------------------------------
def rag_query(user_query: str, top_k: int = TOP_K) -> str:
    # 1) Rewrite follow-up into standalone
    standalone = rewrite_query_with_history(history, user_query)

    # 2) Retrieve (overfetch for re-ranking)
    q_emb = embedder.encode([standalone]).tolist()[0]
    results = collection.query(query_embeddings=[q_emb], n_results=max(top_k * 3, top_k))
    docs = results.get("documents", [[]])[0] if results else []
    metas = results.get("metadatas", [[]])[0] if results else []

    if not docs:
        docs, metas = [], []

    # 3) Re-rank (optional) and keep top_k
    docs, metas = rerank_docs(standalone, docs, metas, top_k)

    # 4) Build prompt + generate
    messages = build_prompt(history, docs, standalone)
    resp = groq_client.chat.completions.create(
        model=GEN_MODEL_NAME,
        messages=messages,
        temperature=TEMPERATURE,
    )
    answer = resp.choices[0].message.content.strip()

    # 5) Append Top Matches Used at the end (for transparency)
    lines = []
    for i, m in enumerate(metas, 1):
        label = m.get("name") or f"line {m.get('source_line')}"
        loc   = ", ".join(filter(None, [m.get("level"), m.get("loc")]))
        if loc:
            lines.append(f"{i}. {label} — {loc}")
        else:
            lines.append(f"{i}. {label}")
    if lines:
        print("\n🔎 Top Matches Used:")
        for l in lines:
            print(l)


    # 6) Update memory
    history.append({"role": "user", "content": user_query})
    history.append({"role": "assistant", "content": answer})

    return answer

# ======================== FASTAPI LAYER (ADDED) =========================
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Airport Buddy Backend", version="1.0.0")

# CORS so Streamlit (localhost:8501) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten to ["http://localhost:8501"] if you prefer
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryIn(BaseModel):
    query: str

class QueryOut(BaseModel):
    answer: str

@app.on_event("startup")
def _startup_build_store():
    # Ensure vector store is ready when the server boots
    print("Initializing vector store…")
    build_collection_if_needed()
    print("Ready. 🚀")

@app.post("/query", response_model=QueryOut)
def query_endpoint(payload: QueryIn):
    """
    Accepts: {"query": "<user text>"}
    Returns: {"answer": "<final bot answer>"}
    """
    answer = rag_query(payload.query)
    print(f"\n[USER]: {payload.query}\n[BOT]: {answer}\n")
    return QueryOut(answer=answer)

# --------------------------- Main loop ---------------------------------
if __name__ == "__main__":
    print("Initializing vector store…")
    build_collection_if_needed()
    print("Hey, I am Fly Buddy — your AI assistant to guide you around the airport. How can I assist you?")

    while True:
        try:
            q = input("\nAsk something: ")
        except (EOFError, KeyboardInterrupt):
            break
        if q.strip().lower() in {"exit", "quit"}:
            break
        print("\n🤖 Bot:", rag_query(q))
