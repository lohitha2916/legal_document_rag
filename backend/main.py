from fastapi import FastAPI
from pydantic import BaseModel
from rag_pipeline import load_or_create_db, get_qa_chain

app = FastAPI()

print("🚀 Starting backend...")

# Initialize DB and QA chain
try:
    db = load_or_create_db()
    qa_chain = get_qa_chain(db)
    print("✅ Backend Ready")
except Exception as e:
    print(f"❌ Error during startup: {e}")


# Request model
class Query(BaseModel):
    question: str


# Home route
@app.get("/")
def home():
    return {"message": "RAG Legal Chatbot API Running"}


# Ask route
@app.post("/ask")
def ask(query: Query):
    try:
        if not qa_chain:
            return {"error": "QA system not initialized"}

        result = qa_chain.invoke({"query": query.question})
        return {"answer": result.get("result", "No answer found")}

    except Exception as e:
        return {"error": str(e)}