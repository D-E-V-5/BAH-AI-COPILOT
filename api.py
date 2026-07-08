from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import ollama
import json

app = FastAPI(title="Telemetry Collision API")
client = QdrantClient(path="qdrant_db")
model = SentenceTransformer("all-MiniLM-L6-v2") 

COLLECTION_NAME = "noc_playbooks"
SIMILARITY_THRESHOLD = 0.10 

class TelemetryData(BaseModel):
    data: dict

@app.post("/api/v1/analyze")
async def analyze_telemetry(payload: TelemetryData):
    test_data_str = json.dumps(payload.data)
    
    query_vector = model.encode(test_data_str).tolist()
    
    search_response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=3
    )
    search_results = search_response.points
    
    highest_score = 0.0
    context_blocks = []
    
    if search_results:
        highest_score = max([hit.score for hit in search_results])
        for hit in search_results:
            db_data = getattr(hit, 'metadata', getattr(hit, 'payload', hit))
            context_blocks.append(f"(Score: {hit.score:.4f}) -> {str(db_data)}")
            
    combined_context = "\n---\n".join(context_blocks)
    
    # Calculate the boolean in Python first
    is_collision = highest_score >= SIMILARITY_THRESHOLD
    collision_status = "COLLISION DETECTED" if is_collision else "CLEAN PASS"
    
    # Pass the exact Python calculation to Llama 3 so it doesn't hallucinate
    system_prompt = f"""You are a strict automated Network Validation API.
    
    HISTORICAL NOISE CONTEXT:
    {combined_context}
    
    INCOMING TEST TELEMETRY:
    {test_data_str}
    
    SYSTEM EVALUATION:
    - Calculated Max Score: {highest_score:.4f}
    - Threshold: {SIMILARITY_THRESHOLD}
    - Status: {collision_status}
    
    INSTRUCTIONS:
    - If Status is 'COLLISION DETECTED', start your response with "ERROR:" and explain the collision based on the context.
    - If Status is 'CLEAN PASS', start your response with "PASS:" and confirm it is safe.
    - DO NOT make up or calculate your own scores. Rely strictly on the System Evaluation above.
    """
    
    response = ollama.chat(model='llama3', messages=[
        {'role': 'user', 'content': system_prompt}
    ])
    
    return {
        "collision_detected": is_collision,
        "max_similarity_score": round(highest_score, 4),
        "analysis": response['message']['content']
    }