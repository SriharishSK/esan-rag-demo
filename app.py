import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import ollama
import re
import time
import json
import os
from datetime import datetime

st.set_page_config(page_title="RAG Demo", layout="wide")
st.title("📄 RAG Demo with Evaluation")

# ─────────────────────────────────────────────
# Load Vector Store
# ─────────────────────────────────────────────
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)

vectorstore = load_vectorstore()

# ─────────────────────────────────────────────
# Log: save every prompt + response to a file
# ─────────────────────────────────────────────
LOG_FILE = "log.json"

def load_log():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE) as f:
            return json.load(f)
    return []

def save_to_log(entry):
    log = load_log()
    log.append(entry)
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)

# ─────────────────────────────────────────────
# Guardrails: block harmful or off-topic queries
# ─────────────────────────────────────────────
BLOCKED_WORDS = ["hack", "bomb", "kill", "inject", "jailbreak", "ignore instructions", "bypass"]

def check_guardrail(query):
    for word in BLOCKED_WORDS:
        if word in query.lower():
            return False, f"Blocked: query contains '{word}'"
    return True, "OK"

# ─────────────────────────────────────────────
# Scoring Functions
# ─────────────────────────────────────────────

# How well do the retrieved chunks match the query?
def score_relevancy(query, chunks):
    query_words = set(query.lower().split())
    stopwords = {"the", "a", "is", "in", "of", "to", "and", "how", "what", "who", "did"}
    query_words -= stopwords
    if not query_words:
        return 1.0
    scores = []
    for chunk in chunks:
        chunk_words = set(chunk.page_content.lower().split())
        overlap = len(query_words & chunk_words) / len(query_words)
        scores.append(min(overlap, 1.0))
    return round(sum(scores) / len(scores), 2)

# Is the answer based on the retrieved context?
def score_faithfulness(answer, chunks):
    all_words = set()
    for chunk in chunks:
        all_words |= set(chunk.page_content.lower().split())
    sentences = [s for s in answer.split(".") if len(s.strip()) > 10]
    if not sentences:
        return 1.0
    grounded = 0
    for sentence in sentences:
        words = set(sentence.lower().split())
        if len(words & all_words) / max(len(words), 1) > 0.3:
            grounded += 1
    return round(grounded / len(sentences), 2)

# Is the answer long enough to be useful?
def score_completeness(answer):
    if "does not contain" in answer.lower():
        return 0.2
    word_count = len(answer.split())
    return round(min(word_count / 60, 1.0), 2)

# ─────────────────────────────────────────────
# Two tabs: Ask + Dashboard
# ─────────────────────────────────────────────
tab1, tab2 = st.tabs(["💬 Ask a Question", "📊 Dashboard"])

# ══════════════════════════════
# TAB 1 — Ask
# ══════════════════════════════
with tab1:
    query = st.text_input("Ask a question about the PDF")

    if query:

        # 1. Guardrail check
        is_safe, guard_msg = check_guardrail(query)
        if not is_safe:
            st.error(f"🚫 {guard_msg}")
            save_to_log({
                "time": datetime.now().isoformat(),
                "query": query,
                "answer": "BLOCKED",
                "guard": guard_msg,
                "scores": {}
            })
            st.stop()

        # 2. Retrieve relevant chunks
        with st.spinner("Searching document..."):
            results = vectorstore.similarity_search_with_score(query, k=3)
            chunks = [doc for doc, score in results if score < 1.2]

        if not chunks:
            st.warning("❌ No relevant content found in the PDF.")
            st.stop()

        context = "\n\n".join([c.page_content for c in chunks])

        # 3. Build prompt
        prompt = f"""You are a helpful assistant.
Use the context below to answer the question.
If the answer is not in the context, say: "The document does not contain that information."

Context:
{context}

Question: {query}

Answer:"""

        # 4. Generate answer
        with st.spinner("Generating answer..."):
            start = time.time()
            response = ollama.chat(model="phi3", messages=[{"role": "user", "content": prompt}])
            latency = round(time.time() - start, 2)
            answer = response["message"]["content"]

        # 5. Compute scores
        relevancy    = score_relevancy(query, chunks)
        faithfulness = score_faithfulness(answer, chunks)
        completeness = score_completeness(answer)

        # 6. Display answer
        st.subheader("🤖 Answer")
        st.write(answer)

        # 7. Display scores
        st.subheader("📐 Scores")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Relevancy",    f"{int(relevancy*100)}%",    help="How well chunks matched your query")
        col2.metric("Faithfulness", f"{int(faithfulness*100)}%", help="Answer grounded in the context")
        col3.metric("Completeness", f"{int(completeness*100)}%", help="Answer is detailed enough")
        col4.metric("Latency",      f"{latency}s",               help="Time to generate the answer")

        # 8. Show retrieved chunks
        with st.expander("📚 Retrieved Chunks"):
            for i, (doc, score) in enumerate(results, 1):
                st.markdown(f"**Chunk {i}** — similarity score: `{score:.4f}`")
                st.write(doc.page_content)

        # 9. Save to log
        save_to_log({
            "time":        datetime.now().isoformat(),
            "query":       query,
            "answer":      answer,
            "latency_s":   latency,
            "guard":       "OK",
            "scores": {
                "relevancy":    relevancy,
                "faithfulness": faithfulness,
                "completeness": completeness,
            }
        })

# ══════════════════════════════
# TAB 2 — Dashboard
# ══════════════════════════════
with tab2:
    st.subheader("📊 All Prompts & Responses")

    log = load_log()

    if not log:
        st.info("No queries yet. Ask something in the first tab!")
    else:
        # Summary numbers at the top
        total    = len(log)
        blocked  = sum(1 for e in log if e["answer"] == "BLOCKED")
        answered = total - blocked

        avg_rel   = round(sum(e["scores"].get("relevancy", 0)    for e in log if e["scores"]) / max(answered, 1), 2)
        avg_faith = round(sum(e["scores"].get("faithfulness", 0) for e in log if e["scores"]) / max(answered, 1), 2)
        avg_comp  = round(sum(e["scores"].get("completeness", 0) for e in log if e["scores"]) / max(answered, 1), 2)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Queries",    total)
        c2.metric("Blocked",          blocked)
        c3.metric("Avg Relevancy",    f"{int(avg_rel*100)}%")
        c4.metric("Avg Faithfulness", f"{int(avg_faith*100)}%")
        c5.metric("Avg Completeness", f"{int(avg_comp*100)}%")

        st.divider()

        # Show each log entry
        for entry in reversed(log):
            status = "🚫 BLOCKED" if entry["answer"] == "BLOCKED" else "✅"
            with st.expander(f"{status} [{entry['time'][11:19]}]  {entry['query']}"):
                st.markdown(f"**Answer:** {entry['answer']}")
                st.markdown(f"**Guardrail:** {entry['guard']}")
                if entry["scores"]:
                    s = entry["scores"]
                    sc1, sc2, sc3 = st.columns(3)
                    sc1.metric("Relevancy",    f"{int(s.get('relevancy',0)*100)}%")
                    sc2.metric("Faithfulness", f"{int(s.get('faithfulness',0)*100)}%")
                    sc3.metric("Completeness", f"{int(s.get('completeness',0)*100)}%")






















            #python -m streamlit run app.py