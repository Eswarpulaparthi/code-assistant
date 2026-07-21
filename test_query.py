import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai
from pinecone import Pinecone, ServerlessSpec

# ----------------------------
# Configuration
# ----------------------------

load_dotenv()
THRESHOLD = 0.70
TOP_K = 10

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

pc = Pinecone(api_key=os.getenv('PINECONE_API'))


llm_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ----------------------------
# Retrieval
# ----------------------------

def retrieve_chunks(query: str,db_name:str,top_k: int = TOP_K):
    query_embedding = model.encode(query).tolist()
    index = pc.Index(db_name)
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    return results


# ----------------------------
# Prompt Builder
# ----------------------------

def build_prompt(query: str, results):
    if not results["matches"]:
        return None

    contexts = []
    

    for match in results["matches"]:
        metadata = match["metadata"]
        doc = metadata["text"]
        if match["score"] >= THRESHOLD:
            context = f"""
            File: {metadata['path']}
            Type: {metadata['type']}
            Class: {metadata.get('class', 'N/A')}
            Name: {metadata['name']}
            Lines: {metadata['start_line']} - {metadata['end_line']}

            {doc}
            """
            contexts.append(context)

    context = "\n\n" + ("=" * 70 + "\n\n").join(contexts)
    if not contexts:
        return None

    prompt = f"""
    You are an expert software engineering assistant.

    Answer ONLY using the provided repository context.

    Rules:
    - Do not make up information.
    - Mention the file path and function/method name whenever possible.
    - If the answer is not found, reply:
    "I couldn't find that information in the indexed repository."

    Repository Context:

    {context}

    Question:
    {query}
    """

    return prompt


# ----------------------------
# Gemini
# ----------------------------

def generate_answer(prompt: str):
    response = llm_client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt
    )

    return response.text


# ----------------------------
# Main Question Handler
# ----------------------------

def ask_question(ques:str,db_name:str):
    query = ques.strip()

    if not query:
        return {"answer": "Please enter a question.", "sources": []}

    results = retrieve_chunks(query,db_name)

    if not results["matches"]:
        return {"answer": "No relevant code found.", "sources": []}

    print("\nRetrieved Chunks\n")
    sources = []
    for match in results["matches"]:
        metadata = match["metadata"]
        sources.append(f"{metadata['name']} {metadata['type']} - {metadata['path']} [score={match['score']:.4f}]")

    prompt = build_prompt(query, results)

    if prompt is None:
        return {"answer": "I couldn't find that information in the indexed repository.", "sources": []}

    answer = generate_answer(prompt)
    sources = [
        {
            "name": m["metadata"]["name"],
            "type": m["metadata"]["type"],
            "path": m["metadata"]["path"],
            "score": round(m["score"], 4),
        }
        for m in results["matches"] if m["score"] >= THRESHOLD
    ]
    return {"answer": answer, "sources": sources}


# ----------------------------
# CLI
# ----------------------------

# def main():
#     while True:
#         print("\n1. Ask a Question")
#         print("2. Exit")

#         choice = input("\nChoice: ").strip()

#         if choice == "1":
#             ask_question()
#         elif choice == "2":
#             break
#         else:
#             print("Invalid choice.")


# if __name__ == "__main__":
#     main()