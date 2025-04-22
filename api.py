import streamlit as st
import requests
from PIL import Image
import os

# FastAPI endpoint
API_URL = "http://127.0.0.1:8000/search"

# Streamlit app UI
st.title("🔍 Image Search with Text Query")
st.write("Enter a description to find matching images.")

query = st.text_input("Text query", "")
top_k = st.slider("Number of results", 1, 10, 5)

if st.button("Search") and query:
    with st.spinner("Searching..."):
        # Send request to FastAPI
        response = requests.post(API_URL, json={"query": query, "top_k": top_k})
        if response.status_code == 200:
            results = response.json()["results"]
            st.success(f"Top {top_k} matches:")
            
            # Display images
            cols = st.columns(len(results))
            for i, (col, img_path) in enumerate(zip(cols, results)):
                if os.path.exists(img_path):
                    col.image(Image.open(img_path), caption=f"Result {i+1}", use_container_width=True)
                else:
                    col.write(f"Image not found: {img_path}")
        else:
            st.error("Failed to get results from backend.")
