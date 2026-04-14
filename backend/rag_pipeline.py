import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

DATA_PATH = "../data"
FAISS_PATH = "../faiss_index"


# ---------------- LOAD OR CREATE VECTOR DB ----------------
def load_or_create_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load existing DB
    if os.path.exists(FAISS_PATH):
        print("📦 Loading existing FAISS index...")
        return FAISS.load_local(
            FAISS_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

    print("🔄 Creating new FAISS index...")

    docs = []

    if not os.path.exists(DATA_PATH):
        raise Exception("❌ data folder not found")

    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf"):
            file_path = os.path.join(DATA_PATH, file)
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())

    if not docs:
        raise Exception("❌ No PDFs found in data folder")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(FAISS_PATH)

    print("✅ FAISS index created")

    return db


# ---------------- QA CHAIN ----------------
def get_qa_chain(db):
    if not api_key:
        raise Exception("❌ GROQ_API_KEY missing in .env")

    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.1-8b-instant"
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": 3}),  # 🔥 better results
        return_source_documents=False
    )

    return qa_chain