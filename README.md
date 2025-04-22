# AI Image Search

A Python-based application for searching images using AI-powered similarity search. This project allows you to index a dataset of images and perform fast, intelligent searches to find visually similar images.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/apoorvshekher/ai-image-search.git
cd ai-image-search
```

### 2. Install Dependencies



It is recommended to use Python 3.11 with a conda environment:

```bash
conda create -n ai-image-search python=3.11
conda activate ai-image-search
pip install -r requirements.txt
```



### 3. Download Images

Run the following command to download images to `dataset/images`:

```bash
python download_images.py
```

### 4. Build the Image Index

```bash
python index.py
```

### 5. Start the API Server

```bash
python api.py
```

### 6. Run the Streamlit App

```bash
streamlit run app.py
```

