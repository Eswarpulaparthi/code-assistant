import os
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi import HTTPException
from ingestion import process_repository
from test_query import ask_question
from fastapi.middleware.cors import CORSMiddleware
from pinecone import Pinecone


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_methods=["*"],
    allow_headers=["*"],
)
class Repo(BaseModel):
    owner: str
    repo: str
    branch: str

class Query(BaseModel):
    question:str
    db_name:str

pc = Pinecone(api_key=os.getenv('PINECONE_API'))

@app.post("/ingest")
def ingest(item:Repo):
    try:
        db_name, count = process_repository(item.owner, item.repo, item.branch)
        return {"success": True, "db_name": db_name, "chunks_indexed": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
def query(item: Query):
    try:
        result = ask_question(item.question,item.db_name)
        return {"success": True, "answer": result["answer"], "sources": result["sources"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/repos")
def list_repos():
    try:
        indexes = pc.list_indexes().names()
        return {"success": True, "repos": indexes}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))