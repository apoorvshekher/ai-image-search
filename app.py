from fastapi import FastAPI, Query
from pydantic import BaseModel
import faiss
import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np

# Load model and processor
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load FAISS index
INDEX_PATH = "index/image_index.faiss"
MAPPING_PATH = "index/image_mapping.txt"
index = faiss.read_index(INDEX_PATH)
with open(MAPPING_PATH, "r") as f:
    image_paths = [line.strip() for line in f]

# FastAPI app
app = FastAPI()

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

@app.post("/search")
def search_images(request: SearchRequest):
    # Embed query
    inputs = processor(text=[request.query], return_tensors="pt").to(device)
    with torch.no_grad():
        text_embedding = model.get_text_features(**inputs)
        text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)

    # Search index
    D, I = index.search(text_embedding.cpu().numpy(), request.top_k)
    results = [image_paths[i] for i in I[0]]
    return {"query": request.query, "results": results}
