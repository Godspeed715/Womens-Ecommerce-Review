# E-Commerce Review Embeddings — Semantic Search & Similarity Analysis

![Women's Clothing Banner](images/clothing.jpg)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Gemini](https://img.shields.io/badge/Gemini-gemini--embedding--001-4285F4)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

A semantic search and similarity project that converts customer feedback into dense vectors using Google Gemini's **`gemini-embedding-001`** model (via Gemini's OpenAI-compatible endpoint), projects them into 2D with **t-SNE**, and retrieves relevant reviews using cosine distance.

---

## Overview

Keyword search misses customer feedback that expresses the same idea in different words (for example, searching for `"fit"` should surface reviews about sizing, silhouette, and drape even when phrasing varies). This project embeds **958 non-empty Women's Clothing E-Commerce reviews** (filtered from 1,000 rows) into a shared vector space to explore rating clusters visually and retrieve semantically similar feedback.

### Key Concepts
- **OpenAI-compatible Gemini endpoint** (`https://generativelanguage.googleapis.com/v1beta/openai/`) with the `openai` Python SDK
- **Chunked batch embedding generation** (`batch_size=100`) using `gemini-embedding-001`
- **Data cleaning** (filtering 42 missing/blank review rows and escaping `$` delimiters before plotting)
- **Dimensionality reduction** with reproducible t-SNE projection (`perplexity=5`, `random_state=42`) colored by star rating
- **Semantic search & similarity lookup** via cosine distance (`scipy.spatial.distance.cosine`)

---

## Dataset Summary

File: [`data/womens_clothing_e-commerce_reviews.csv`](data/womens_clothing_e-commerce_reviews.csv)

| Metric | Value |
| --- | --- |
| Total rows | 1,000 |
| Non-empty reviews embedded | 958 |
| Missing/empty `Review Text` (filtered) | 42 |
| Columns | 11 (`Review ID`, `Clothing ID`, `Age`, `Title`, `Review Text`, `Rating`, `Recommended IND`, `Positive Feedback Count`, `Division Name`, `Department Name`, `Class Name`) |

**Department breakdown (all 1,000 rows):** Tops (489), Dresses (198), Bottoms (155), Intimate (87), Jackets (61), Trend (10)  
**Rating breakdown (all 1,000 rows):** 1★ (27), 2★ (72), 3★ (127), 4★ (228), 5★ (546)

---

## Repository Structure

```text
ecommerce-review-embeddings/
├── data/
│   └── womens_clothing_e-commerce_reviews.csv   # 1,000 customer review records
├── images/
│   └── clothing.jpg                             # Project banner image
├── review_embeddings_analysis.ipynb             # End-to-end analysis notebook
├── requirements.txt                             # Python dependencies
├── .env.example                                 # Environment variable template
├── .gitignore                                   # Excludes secrets, caches, & checkpoints
└── README.md                                    # Project documentation
```

---

## Quick Start

### 1. Clone the repository & create a virtual environment

```bash
git clone https://github.com/Godspeed715/ecommerce-review-embeddings.git
cd ecommerce-review-embeddings
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your Gemini API key

Copy `.env.example` to `.env` and add your Google AI Studio Gemini API key:

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run the notebook

```bash
jupyter notebook review_embeddings_analysis.ipynb
```

Run the cells sequentially from top to bottom. Embeddings are generated in chunks of 100 reviews per API request.

---

## Design Decisions

- **OpenAI-compatible endpoint:** Pointing `OpenAI(api_key=..., base_url="https://generativelanguage.googleapis.com/v1beta/openai/")` keeps the client portable across compatible providers.
- **Chunked batching (`batch_size=100`):** Splits the 958 reviews into smaller batches to stay within per-request limits while avoiding 958 individual round-trips.
- **Missing text filtering:** Drops the 42 empty/null rows (with `reset_index(drop=True)`) before embedding so ratings stay aligned with the 958 vectors and blank strings are never sent to the API.
- **Matplotlib `$` escaping:** Replaces literal `$` characters with `\$` so price strings are not parsed as LaTeX math delimiters in annotations.
- **Rating-colored t-SNE plot:** Colors points by star rating (`1–5`) with an optional `NUM_SAMPLE_ANNOTATIONS` toggle for truncated spot-checks instead of overlapping full-text labels.
- **Self-match behavior:** The sample query (`"Absolutely wonderful - silky and sexy and comfortable"`) exists as row 0 in the dataset, so its top match has cosine distance ≈ 0.0.
