"""
Marsh Warden - Flask Backend
Full-stack RAG Chatbot with FAISS, Gemma-3-4B-IT, Google OAuth, and SSE streaming.
"""

import os
import json
import uuid
import time
import logging
import threading
import queue
from datetime import datetime
from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
from dotenv import load_dotenv
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
GOOGLE_CLIENT_ID     = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI  = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:5173/auth/callback")

INDEX_FILES = [
    os.getenv("INDEX_FILE_1", "pdf_index_enhanced1.pkl"),
    os.getenv("INDEX_FILE_2", "pdf_index_enhanced2.pkl"),
    os.getenv("INDEX_FILE_3", "pdf_index_enhanced3.pkl"),
]
PDF_FOLDER  = os.getenv("PDF_FOLDER", "./pdfs")
MODEL_NAME  = os.getenv("GEMINI_MODEL_NAME", "gemma-3-4b-it")
THINKING_MODEL_NAME = os.getenv("GEMINI_THINKING_MODEL_NAME", "gemma-3-12b-it")
MAX_CONCURRENT_REQUESTS = max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "30")))
REQUEST_SLOT_TIMEOUT_SECONDS = max(1, int(os.getenv("REQUEST_SLOT_TIMEOUT_SECONDS", "20")))

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
if not GOOGLE_API_KEY:
    logger.warning("No GOOGLE_API_KEY value found in .env!")

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STORE (in-memory; swap for Redis/SQLite in production)
# ─────────────────────────────────────────────────────────────────────────────
sessions: dict[str, dict] = {}   # session_id -> {messages:[], title:str, updated_at:float}
sessions_lock = threading.Lock()

def get_or_create_session(session_id: str) -> dict:
    with sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = {
                "session_id": session_id,
                "messages": [],
                "title": f"Session {session_id[:8]}",
                "created_at": time.time(),
                "updated_at": time.time(),
            }
        return sessions[session_id]

def update_session_title(session_id: str, user_msg: str):
    with sessions_lock:
        if session_id in sessions and sessions[session_id]["title"].startswith("Session"):
            sessions[session_id]["title"] = user_msg[:50] + ("…" if len(user_msg) > 50 else "")

# ─────────────────────────────────────────────────────────────────────────────
# RAG PIPELINE – lazy-loaded singleton
# ─────────────────────────────────────────────────────────────────────────────
_pipeline = None
_pipeline_lock = threading.Lock()
request_slots = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)

def get_pipeline():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline
        try:
            from rag_pipeline2 import RAGPipeline2

            model_params = {
                "llm_type": "gemini",
                "google_api_key": GOOGLE_API_KEY,
                "gemini_model": MODEL_NAME,
                "fast_gemini_model": MODEL_NAME,
                "thinking_gemini_model": THINKING_MODEL_NAME,
            }
            pipeline = RAGPipeline2(
                pdf_folder=PDF_FOLDER,
                index_file=INDEX_FILES,
                model_params=model_params,
            )
            existing = [f for f in INDEX_FILES if os.path.exists(f)]
            if existing:
                loaded = pipeline.load_index()
                if loaded:
                    logger.info(f"✅ Pipeline loaded from {len(existing)} index file(s).")
                else:
                    logger.warning("Index load returned False; building fresh index.")
                    pipeline.build_index()
            else:
                logger.warning("No index files found on disk. Starting without index (upload PDFs to build).")
            _pipeline = pipeline
        except ImportError as e:
            logger.error(f"Failed to import RAGPipeline2: {e}. Running in stub mode.")
            _pipeline = None
        except Exception as e:
            logger.error(f"Pipeline init error: {e}")
            _pipeline = None
    return _pipeline


# ─────────────────────────────────────────────────────────────────────────────
# HEALTH
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/health")
def health():
    pipeline = get_pipeline()
    return jsonify({
        "status": "healthy",
        "pipeline_ready": pipeline is not None,
        "model": MODEL_NAME,
        "thinking_model": THINKING_MODEL_NAME,
        "max_concurrent_requests": MAX_CONCURRENT_REQUESTS,
        "sessions": len(sessions),
        "timestamp": datetime.utcnow().isoformat(),
    })


# ─────────────────────────────────────────────────────────────────────────────
# GOOGLE OAUTH
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/auth/exchange-token", methods=["POST"])
def exchange_token():
    data = request.get_json(force=True)
    code = data.get("code")
    if not code:
        return jsonify({"error": "Missing code"}), 400

    token_url = "https://oauth2.googleapis.com/token"
    payload = {
        "client_id":     GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "code":          code,
        "grant_type":    "authorization_code",
        "redirect_uri":  GOOGLE_REDIRECT_URI,
    }
    r = requests.post(token_url, data=payload, timeout=15)
    if r.status_code != 200:
        logger.error(f"Token exchange failed: {r.text}")
        return jsonify({"error": "Token exchange failed", "detail": r.text}), 400

    return jsonify(r.json())


@app.route("/api/auth/userinfo")
def userinfo():
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return jsonify({"error": "Missing bearer token"}), 401

    access_token = auth.split(" ", 1)[1]
    r = requests.get(
        "https://www.googleapis.com/oauth2/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=15,
    )
    if r.status_code != 200:
        return jsonify({"error": "Failed to get user info"}), 401
    return jsonify(r.json())


# ─────────────────────────────────────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────────────────────────────────────
AVAILABLE_MODELS = [
    {"key": "gemma-3-4b-it",     "name": "Gemma 3 4B IT",     "type": "gemini", "is_current": True},
    {"key": "gemma-3-2b-it",     "name": "Gemma 3 2B IT",     "type": "gemini", "is_current": False},
    {"key": "gemma-3-12b-it",    "name": "Gemma 3 12B IT",    "type": "gemini", "is_current": False},
    {"key": "gemma-3-27b-it",    "name": "Gemma 3 27B IT",    "type": "gemini", "is_current": False},
    {"key": "gemini-1.5-flash",  "name": "Gemini 1.5 Flash",  "type": "gemini", "is_current": False},
]

@app.route("/api/models")
def models():
    for m in AVAILABLE_MODELS:
        m["is_current"] = m["key"] == MODEL_NAME
    return jsonify({"available_models": AVAILABLE_MODELS, "current_model": MODEL_NAME})


@app.route("/api/switch-model", methods=["POST"])
def switch_model():
    global MODEL_NAME
    data = request.get_json(force=True)
    new_model = data.get("model", MODEL_NAME)
    MODEL_NAME = new_model
    model_info = next((m for m in AVAILABLE_MODELS if m["key"] == new_model), AVAILABLE_MODELS[0])
    return jsonify({"success": True, "model": new_model, "model_info": model_info})


# ─────────────────────────────────────────────────────────────────────────────
# STATS & SOURCES
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/stats")
def stats():
    pipeline = get_pipeline()
    if pipeline is None:
        return jsonify({"total_chunks": 0, "status": "pipeline_not_ready"})
    try:
        return jsonify(pipeline.get_stats())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/sources")
def sources():
    pipeline = get_pipeline()
    if pipeline is None or not hasattr(pipeline, "documents") or not pipeline.documents:
        return jsonify({"sources": []})
    src_map: dict[str, int] = {}
    for doc in pipeline.documents:
        s = doc.metadata.get("source", "Unknown")
        src_map[s] = src_map.get(s, 0) + 1
    sources_list = [{"filename": k, "chunks": v} for k, v in src_map.items()]
    return jsonify({"sources": sources_list})


# ─────────────────────────────────────────────────────────────────────────────
# SESSION MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/sessions")
def list_sessions():
    with sessions_lock:
        sess_list = sorted(sessions.values(), key=lambda s: s["updated_at"], reverse=True)
    return jsonify({"sessions": [
        {"session_id": s["session_id"], "title": s["title"], "updated_at": s["updated_at"],
         "message_count": len(s["messages"])}
        for s in sess_list
    ]})


@app.route("/api/session/<session_id>")
def get_session(session_id):
    sess = get_or_create_session(session_id)
    return jsonify({
        "session_id": session_id,
        "messages": sess["messages"],
        "title": sess["title"],
    })


@app.route("/api/session/<session_id>", methods=["DELETE"])
def delete_session(session_id):
    with sessions_lock:
        sessions.pop(session_id, None)
    return jsonify({"success": True})


@app.route("/api/clear-history", methods=["POST"])
def clear_history():
    data = request.get_json(force=True)
    session_id = data.get("session_id", "")
    with sessions_lock:
        if session_id in sessions:
            sessions[session_id]["messages"] = []
            sessions[session_id]["title"] = f"Session {session_id[:8]}"
    return jsonify({"success": True})


# ─────────────────────────────────────────────────────────────────────────────
# NON-STREAMING CHAT FALLBACK
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
def chat():
    data      = request.get_json(force=True)
    message   = data.get("message", "").strip()
    session_id = data.get("session_id") or str(uuid.uuid4())
    mode = data.get("mode", "fast")
    logger.info(f"/api/chat request received: mode={mode}, fast_model={MODEL_NAME}, thinking_model={THINKING_MODEL_NAME}")

    if not message:
        return jsonify({"error": "Empty message"}), 400

    pipeline = get_pipeline()
    if pipeline is None:
        return jsonify({
            "answer": "⚠️ The RAG pipeline is not ready. Please check that index files exist and the backend started correctly.",
            "sources": [],
            "session_id": session_id,
        })

    sess = get_or_create_session(session_id)
    update_session_title(session_id, message)
    if _is_non_document_message(message):
        answer = _small_talk_response(message)
        sources = []
        msg_id = str(uuid.uuid4())
        with sessions_lock:
            sessions[session_id]["messages"].append({
                "id": msg_id + "_u", "role": "user",    "content": message,
                "timestamp": datetime.utcnow().isoformat(), "sources": [],
            })
            sessions[session_id]["messages"].append({
                "id": msg_id + "_a", "role": "assistant", "content": answer,
                "timestamp": datetime.utcnow().isoformat(), "sources": sources,
            })
            sessions[session_id]["updated_at"] = time.time()
        return jsonify({"answer": answer, "sources": sources, "session_id": session_id})

    # Sync conversation history into pipeline
    history_msgs = [{"role": m["role"], "content": m["content"]} for m in sess["messages"]]
    acquired = request_slots.acquire(timeout=REQUEST_SLOT_TIMEOUT_SECONDS)
    if not acquired:
        return jsonify({
            "error": "Server is busy. Please retry in a few seconds.",
            "session_id": session_id,
        }), 503

    try:
        answer, source_docs = pipeline.query_with_sources(message, mode=mode, history=history_msgs)
    except Exception as e:
        logger.error(f"Pipeline query error: {e}")
        answer = f"❌ Error: {str(e)}"
        source_docs = []
    finally:
        if hasattr(pipeline, "_clear_active_request_model"):
            pipeline._clear_active_request_model()
        request_slots.release()

    sources = _extract_sources(source_docs)

    # Persist to session
    msg_id = str(uuid.uuid4())
    with sessions_lock:
        sessions[session_id]["messages"].append({
            "id": msg_id + "_u", "role": "user",    "content": message,
            "timestamp": datetime.utcnow().isoformat(), "sources": [],
        })
        sessions[session_id]["messages"].append({
            "id": msg_id + "_a", "role": "assistant", "content": answer,
            "timestamp": datetime.utcnow().isoformat(), "sources": sources,
        })
        sessions[session_id]["updated_at"] = time.time()

    return jsonify({"answer": answer, "sources": sources, "session_id": session_id})


# ─────────────────────────────────────────────────────────────────────────────
# STREAMING CHAT  (SSE)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    data       = request.get_json(force=True)
    message    = data.get("message", "").strip()
    session_id = data.get("session_id") or str(uuid.uuid4())
    mode       = data.get("mode", "fast")  # 'fast' | 'thinking'
    logger.info(f"/api/chat/stream request received: mode={mode}, fast_model={MODEL_NAME}, thinking_model={THINKING_MODEL_NAME}")

    if not message:
        return jsonify({"error": "Empty message"}), 400

    pipeline = get_pipeline()

    def generate():
        # ── Send session_id immediately ───────────────────────────────────
        yield _sse({"type": "session_id", "content": session_id})

        if pipeline is None:
            yield _sse({"type": "error", "content": "RAG pipeline not ready. Check index files."})
            yield _sse_done()
            return

        sess = get_or_create_session(session_id)
        update_session_title(session_id, message)
        if _is_non_document_message(message):
            answer = _small_talk_response(message)
            yield _sse({"type": "answer", "content": answer})
            msg_id = str(uuid.uuid4())
            with sessions_lock:
                sess["messages"].append({
                    "id": msg_id + "_u", "role": "user",    "content": message,
                    "timestamp": datetime.utcnow().isoformat(), "sources": [], "mode": mode,
                })
                sess["messages"].append({
                    "id": msg_id + "_a", "role": "assistant", "content": answer,
                    "timestamp": datetime.utcnow().isoformat(), "sources": [], "mode": mode,
                })
                sess["updated_at"] = time.time()
            yield _sse_done()
            return

        history_msgs = [{"role": m["role"], "content": m["content"]} for m in sess["messages"]]
        acquired = request_slots.acquire(timeout=REQUEST_SLOT_TIMEOUT_SECONDS)
        if not acquired:
            yield _sse({"type": "error", "content": "Server is busy. Please retry in a few seconds."})
            yield _sse_done()
            return

        # ── Run pipeline query in a thread; stream results via queue ──────
        result_queue: queue.Queue = queue.Queue()

        def run_query():
            try:
                answer, source_docs = pipeline.query_with_sources(message, mode=mode, history=history_msgs)
                result_queue.put(("full_answer", answer))
                result_queue.put(("sources", _extract_sources(source_docs)))
            except Exception as e:
                result_queue.put(("error", str(e)))
            finally:
                if hasattr(pipeline, "_clear_active_request_model"):
                    pipeline._clear_active_request_model()
                request_slots.release()
                result_queue.put(("done", None))

        t = threading.Thread(target=run_query, daemon=True)
        t.start()

        full_answer = ""
        sources = []
        timeout = 300 if mode == "thinking" else 120

        start = time.time()
        while True:
            if time.time() - start > timeout:
                yield _sse({"type": "error", "content": "The request took too long. Returning the best available sourced answer."})
                break
            try:
                event_type, payload = result_queue.get(timeout=1.0)
            except queue.Empty:
                # Keep connection alive
                yield ": ping\n\n"
                continue

            if event_type == "full_answer":
                # Non-streaming fallback: stream the answer word-by-word
                full_answer = payload
                words = full_answer.split(" ")
                chunk_size = 5
                for i in range(0, len(words), chunk_size):
                    part = " ".join(words[i:i+chunk_size])
                    if i + chunk_size < len(words):
                        part += " "
                    yield _sse({"type": "answer", "content": part})
                    time.sleep(0.01)

            elif event_type == "sources":
                sources = payload or []
                if sources:
                    yield _sse({"type": "sources", "content": sources})

            elif event_type == "error":
                yield _sse({"type": "error", "content": payload})
                break

            elif event_type == "done":
                break

        # ── Persist exchange to session ───────────────────────────────────
        if full_answer:
            msg_id = str(uuid.uuid4())
            with sessions_lock:
                sess["messages"].append({
                    "id": msg_id + "_u", "role": "user",    "content": message,
                    "timestamp": datetime.utcnow().isoformat(), "sources": [], "mode": mode,
                })
                sess["messages"].append({
                    "id": msg_id + "_a", "role": "assistant", "content": full_answer,
                    "timestamp": datetime.utcnow().isoformat(), "sources": sources, "mode": mode,
                })
                sess["updated_at"] = time.time()

        yield _sse_done()

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":  "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"

def _sse_done() -> str:
    return "data: [DONE]\n\n"

def _normalize_message(text: str) -> str:
    return " ".join((text or "").strip().lower().split())

def _is_small_talk_message(text: str) -> bool:
    normalized = _normalize_message(text)
    return normalized in {
        "hi",
        "hello",
        "hey",
        "hi there",
        "hello there",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "how are you?",
    }

def _is_non_document_message(text: str) -> bool:
    normalized = _normalize_message(text)
    meta_patterns = (
        "who are you",
        "what are you",
        "describe who are you",
        "describe yourself",
        "tell me about yourself",
        "what can you do",
        "how can you help",
        "what is your purpose",
        "what's your purpose",
        "are you a bot",
        "are you ai",
        "can you help me",
        "thanks",
        "thank you",
        "bye",
        "goodbye",
    )
    return any(pattern in normalized for pattern in meta_patterns) or _is_small_talk_message(text)

def _small_talk_response(text: str) -> str:
    normalized = _normalize_message(text)
    if normalized in {"how are you", "how are you?"}:
        return "I’m ready to help with wetland conservation and environmental policy questions. Ask a document-based question when you’re ready."
    if any(pattern in normalized for pattern in ("who are you", "what are you", "describe yourself", "tell me about yourself")):
        return "I’m Marsh Warden, an AI assistant for wetland conservation and environmental policy questions. I answer best when you ask document-based questions about the knowledge base."
    if any(pattern in normalized for pattern in ("what can you do", "how can you help", "can you help me", "what is your purpose", "what's your purpose")):
        return "I can help summarize, explain, and compare information from the wetland conservation and environmental policy documents in this system."
    if any(pattern in normalized for pattern in ("thanks", "thank you", "bye", "goodbye")):
        return "You’re welcome. Ask another document-based question whenever you’re ready."
    return "Hello. I can help with wetland conservation and environmental policy questions from the document collection."

def _extract_sources(docs) -> list:
    """Format retrieved docs for the UI."""
    try:
        docs = docs or []
        sources = []
        for i, doc in enumerate(docs[:8]):
            meta = getattr(doc, "metadata", {})
            sources.append({
                "rank":            i + 1,
                "filename":        meta.get("source", "Unknown"),
                "page":            meta.get("page", "?"),
                "type":            meta.get("type", "text"),
                "content":         doc.page_content[:300],
                "relevance_score": round(1.0 / (i + 1), 3),
            })
        return sources
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("🌿 Starting Marsh Warden backend...")
    logger.info(f"   Model        : {MODEL_NAME}")
    logger.info("   API keys     : 1 key loaded" if GOOGLE_API_KEY else "   API keys     : 0 keys loaded")
    logger.info(f"   Concurrency  : {MAX_CONCURRENT_REQUESTS} concurrent request slot(s)")
    logger.info(f"   Index files  : {INDEX_FILES}")

    # Pre-warm pipeline in background
    threading.Thread(target=get_pipeline, daemon=True).start()

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
