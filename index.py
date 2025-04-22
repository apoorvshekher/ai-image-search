import os
import faiss
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
import numpy as np

# Paths
IMAGE_FOLDER = "dataset/images/"
INDEX_SAVE_PATH = "index/image_index.faiss"

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Image transform (if using direct torch transform instead of processor)
def load_image(path):
    image = Image.open(path).convert("RGB")
    return image

# List all image paths
image_paths = [os.path.join(IMAGE_FOLDER, f) for f in os.listdir(IMAGE_FOLDER)
               if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

# Generate image embeddings
image_embeddings = []
image_names = []

print("Generating image embeddings...")
for path in tqdm(image_paths):
    image = load_image(path)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)  # Normalize
    image_embeddings.append(embedding.cpu().numpy())
    image_names.append(path)

image_embeddings = np.vstack(image_embeddings).astype("float32")

# Create FAISS index
dimension = image_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine similarity with normalized vectors)
index.add(image_embeddings)

# Save index and mapping
faiss.write_index(index, INDEX_SAVE_PATH)
with open("index/image_mapping.txt", "w") as f:
    for name in image_names:
        f.write(name + "\n")

print("Indexing complete.")
