from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from app.services.rag_service import RAGService
from app.models import ChatRequest

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = RAGService()

@app.get("/")
def root():
    return {"status": "ContextGuard-RAG running"}

@app.post("/upload")
async def upload_doc(file: UploadFile = File(...)):
    content = await file.read()
    rag_service.index_document(content.decode())
    return {"status": "document indexed"}

@app.post("/chat")
async def chat(request: ChatRequest):
    response = rag_service.generate_answer(
        request.question,
        request.session_id
    )
    return {"answer": response}
