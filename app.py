import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import ollama

st.title("📄 RAG Demo  with Sample PDFs")

# -----------------------------
# Cache Embeddings
# -----------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# -----------------------------
# Cache Vector Store
# -----------------------------
@st.cache_resource
def load_vectorstore():
    embeddings = load_embeddings()
    return FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

vectorstore = load_vectorstore()

query = st.text_input("Ask a question from the PDF")

if query:
    with st.spinner("🔎 Searching relevant chunks..."):
        results = vectorstore.similarity_search_with_score(query, k=3)
        relevant_docs = [(doc, score) for doc, score in results if score < 1.2]

    if not relevant_docs:
        st.write("❌ Question not related to the PDF.")
    else:
        context = "\n\n".join([doc.page_content for doc, _ in relevant_docs])

        prompt = f"""
You are a helpful assistant.

You are answering questions using a document.

Rules:
1. Prioritize using the information in the context.
2. You can use general cricket knowledge to clarify answers.
3. Avoid hallucinating or inventing details not in context.
4. If the answer is not clearly present in the context, say:
   "The document does not contain that information."

Context:
{context}

Question:
{query}

Answer clearly:
"""

        with st.spinner("🤖 Generating answer..."):
            response = ollama.chat(
                model="phi3",
                messages=[{"role": "user", "content": prompt}]
            )
            answer = response["message"]["content"]

        st.subheader("🤖 Answer")
        st.write(answer)

        st.subheader("📚 Retrieved Chunks")
        for i, (doc, score) in enumerate(relevant_docs, 1):
            st.write(f"### Chunk {i}")
            st.write(doc.page_content)
            st.write(f"Similarity Score: {score:.4f}")
























            #python -m streamlit run app.py