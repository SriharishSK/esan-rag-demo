from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import re

pdf_files = ["pdfs/kohli2.pdf", "pdfs/sriharish.pdf"]  # Add all PDFs here
documents = []

print("Loading PDFs...")
for pdf in pdf_files:
    loader = PyPDFLoader(pdf)
    docs = loader.load()
    documents.extend(docs)

print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
docs = splitter.split_documents(documents)

print("Preprocessing chunks for key facts...")
processed_docs = []

for doc in docs:
    text = doc.page_content
    
    # Extract key sentences (simple regex examples)
    key_sentences = []
    
    # Centuries
    centuries = re.findall(r'\b\d+\s+centuries?\b', text, re.IGNORECASE)
    if centuries:
        key_sentences.append(" ".join(centuries))
    
    # IPL wins
    ipl_wins = re.findall(r'\b(RCB|Royal Challengers|Bangalore)\b.*?\b\d{4}\b', text, re.IGNORECASE)
    if ipl_wins:
        key_sentences.append(" ".join(ipl_wins))
    
    # Awards
    awards = re.findall(r'\b(Arjuna Award|Padma Shri|Khel Ratna Award)\b', text)
    if awards:
        key_sentences.append(", ".join(awards))
    
    # Use only key sentences if found, else full text
    new_doc_content = "\n".join(key_sentences) if key_sentences else text
    doc.page_content = new_doc_content
    processed_docs.append(doc)

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Creating vector database...")
vectorstore = FAISS.from_documents(processed_docs, embeddings)
vectorstore.save_local("vectorstore")

print("✅ Vector database with key facts created successfully!")