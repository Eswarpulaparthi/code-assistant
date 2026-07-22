import os
import re
import ast
import time
import requests
import base64
import hashlib
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

load_dotenv()
session = requests.Session()
session.headers.update({
    "Authorization": f"Bearer {os.getenv('GITHUB_API')}",
    "Accept": "application/vnd.github+json"
})

_pc = None
_model = None

def get_pinecone():
    global _pc
    if _pc is None:
        api_key = os.getenv('PINECONE_API')
        if not api_key:
            raise RuntimeError("PINECONE_API environment variable is not set")
        _pc = Pinecone(api_key=api_key)
    return _pc

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return _model

def get_repository_tree(owner: str, repo: str, branch: str):
    url = (
        f"https://api.github.com/repos/"
        f"{owner}/{repo}/git/trees/{branch}?recursive=1"
    )

    response = session.get(url)
    response.raise_for_status()

    return response.json()["tree"]


def get_python_files(tree):
    return [
        item
        for item in tree
        if item["type"] == "blob" and item["path"].endswith(".py")
    ]


def get_file_content(blob_url: str):
    response = session.get(blob_url)
    response.raise_for_status()

    blob = response.json()

    return base64.b64decode(blob["content"]).decode("utf-8")


def create_chunk(node, lines, path, chunk_type, class_name=None):
    start = node.lineno
    if node.decorator_list:
        start = min(d.lineno for d in node.decorator_list)
    return {
        "name": node.name,
        "class": class_name,
        "type": chunk_type,
        "path": path,
        "start_line": start,
        "end_line": node.end_lineno,
        "code": "\n".join(lines[start - 1 : node.end_lineno]),
    }

def extract_functions(code: str,path:str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    lines = code.splitlines()
    chunks=[]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            chunk_type = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            chunks.append(create_chunk(node, lines, path, chunk_type))
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    chunk_type = "async_method" if isinstance(child, ast.AsyncFunctionDef) else "method"
                    chunks.append(create_chunk(child,lines,path,chunk_type,node.name))
    return chunks


def generate_embeddings(chunks):
    ids=[]
    embeddings=[]
    documents=[]
    metadatas=[]
    for chunk in chunks:
        unique = (
            f"{chunk['path']}:"
            f"{chunk.get('class', '')}:"
            f"{chunk['name']}"
        )
        id = hashlib.sha256(unique.encode()).hexdigest()
        ids.append(id)
        embedding_text= f"""
        Type: {chunk['type']}
        Name: {chunk['name']}
        File: {chunk['path']}
        """
        if chunk.get("class"):
            embedding_text += f"Class: {chunk['class']}\n"

        embedding_text += f"\n{chunk['code']}"

        metadata = {
            "type": chunk["type"],
            "name": chunk["name"],
            "path": chunk["path"],
            "start_line": chunk["start_line"],
            "end_line": chunk["end_line"],
        }
        if chunk.get("class"):
            metadata["class"] = chunk["class"]
        metadatas.append(metadata)
        documents.append(chunk["code"])
        embedding = get_model().encode(
            embedding_text
        ).tolist()
        embeddings.append(embedding)
    return ids,embeddings,documents,metadatas
    

def make_db_name(owner: str, repo: str) -> str:
    raw = f"{owner}-{repo}".lower()
    return re.sub(r"[^a-z0-9-]", "-", raw)


def process_repository(owner: str, repo: str, branch: str):
    db_name = make_db_name(owner, repo)
    tree = get_repository_tree(owner, repo, branch)
    python_files = get_python_files(tree)
    all_chunks = []

    for file in python_files:
        code = get_file_content(file["url"])

        chunks = extract_functions(
            code=code,
            path=file["path"],
        )
        all_chunks.extend(chunks)
    if not all_chunks:
        return db_name, 0
    ids, embeddings, documents, metadatas = generate_embeddings(all_chunks)
    vectors = []
    for i in range(len(ids)):
        vectors.append({
            "id":ids[i],
            "values":embeddings[i],
            "metadata":{
                **metadatas[i],
                "text":documents[i]
            }
        })
    if db_name not in get_pinecone().list_indexes().names():
        get_pinecone().create_index(
            name=db_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        while not get_pinecone().describe_index(db_name).status["ready"]:
            time.sleep(1)
    index = get_pinecone().Index(db_name)
    BATCH_SIZE = 100
    for i in range(0, len(vectors), BATCH_SIZE):
        index.upsert(vectors=vectors[i:i+BATCH_SIZE])
    return db_name, len(vectors)

