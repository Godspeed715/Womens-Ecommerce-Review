# E-Commerce Review Embeddings — Semantic Search & Similarity Analysis

![Women's Clothing Banner](images/clothing.jpg)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenAI](https://img.shields.io/badge/OpenAI-text--embedding--3--small-412991)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

An AI engineering portfolio project that turns raw customer feedback into dense semantic vectors using OpenAI's **`text-embedding-3-small`** model, projects them into 2D with **t-SNE**, and supports **concept-based semantic search** and **review similarity lookup** using cosine distance.

---

## Overview

Keyword search misses customer feedback that expresses the same idea in different words (e.g., searching for `"fit"` should surface reviews about sizing, silhouette, and drape even when phrasing varies). This project embeds **1,000 Women's Clothing E-Commerce reviews** into a shared vector space to uncover semantic relationships, explore rating clusters visually, and retrieve relevant customer feedback.

### Key AI Engineering Concepts Demonstrated
- **Batched embedding generation** using the OpenAI Embeddings API (`text-embedding-3-small`, 1,536 dimensions)
- **Defensive data preparation** (filtering the 42 missing/blank reviews to avoid embedding `"nan"` or empty strings, and escaping `$` delimiters before plotting)
- **High-dimensional vector visualization** with reproducible t-SNE projection (`perplexity=5`, `random_state=42`) colored by star rating
- **Semantic retrieval** via cosine distance (`scipy.spatial.distance.cosine`) rather than exact keyword matching
- **Reusable similarity search API** (`get_similar_reviews(review, top_k=3)`) with clear documentation of edge cases

---

## Dataset Summary

File: [`data/womens_clothing_e-commerce_reviews.csv`](data/womens_clothing_e-commerce_reviews.csv)

| Metric | Value |
| --- | --- |
| Total rows | 1,000 |
| Columns | 11 (`Review ID`, `Clothing ID`, `Age`, `Title`, `Review Text`, `Rating`, `Recommended IND`, `Positive Feedback Count`, `Division Name`, `Department Name`, `Class Name`) |
| Missing/empty `Review Text` | 42 |

**Department breakdown:** Tops (489), Dresses (198), Bottoms (155), Intimate (87), Jackets (61), Trend (10)  
**Rating breakdown:** 1★ (27), 2★ (72), 3★ (127), 4★ (228), 5★ (546)

---

## Repository Structure

```text
ecommerce-review-embeddings/
├── data/
│   └── womens_clothing_e-commerce_reviews.csv   # 1,000 customer review records
├── images/
│   └── clothing.jpg                             # Project banner image
├── review_embeddings_analysis.ipynb             # Fully commented end-to-end notebook
├── requirements.txt                             # Python dependencies
├── .env.example                                 # Environment variable template
├── .gitignore                                   # Excludes secrets, caches, & unused vector DB files
└── README.md                                    # Project documentation
```

---

## Quick Start

### 1. Clone the repository & create a virtual environment

```bash
git clone <your-repo-url>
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

### 3. Configure your OpenAI API key

Copy `.env.example` to `.env` and add your API key (never commit `.env` to Git):

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 4. Run the notebook

```bash
jupyter notebook review_embeddings_analysis.ipynb
```

Run the cells sequentially from top to bottom. Generating embeddings for all 1,000 reviews executes in a single batched API call.

---

## Example Output

From the original run searching for the concept **`"fit"`** using cosine distance:

> `"Nice fit and flare style, not clingy at all. i got the grey color, petite large, fits perfect. will wear with tights/boots or booties. lots of color options to accessorize with."`

> *Note:* The refactored notebook clears previous heavy cell outputs (including the original DataLab `pip install` logs and a dense overlapping scatter plot) so the repository stays lightweight and clean. Re-run the notebook with your API key to reproduce all outputs and the updated rating-colored t-SNE chart.

---

## Engineering Notes & Design Decisions

- **Filtered missing review text:** The 42 empty/null rows are dropped (with `reset_index(drop=True)`) prior to embedding so the pipeline neither embeds literal `"nan"` strings nor sends invalid empty strings to the OpenAI API, while keeping ratings aligned with the 958 embedded vectors.
- **Single OpenAI client instance:** Refactored `create_embedding()` to reuse a module-level `OpenAI()` client instead of creating a new client on every call.
- **Matplotlib `$` escaping:** Review text contains price strings with `$` signs, which matplotlib treats as LaTeX math delimiters during annotation; replacing `$` with `\$` prevents rendering crashes.
- **Readable t-SNE visualization:** Annotating all 1,000 full-length review strings on a single chart creates an unreadable wall of overlapping text. The notebook now colors points by `Rating` and offers an optional `NUM_SAMPLE_ANNOTATIONS` toggle for truncated spot-checks.
- **Self-match awareness:** The sample similarity query (`"Absolutely wonderful - silky and sexy and comfortable"`) exists as row 0 in the dataset, so its #1 match has cosine distance ≈ 0.0 unless excluded.
- **Unused starter artifacts excluded:** The original DataLab workspace included a pre-populated `chroma/` directory and a `pysqlite3` shim that were not used by the analysis code. They are excluded via `.gitignore` to keep the repo focused and reproducible.

---

## Potential Next Steps

- Persist generated embeddings (e.g., `.npy`, Parquet, or ChromaDB) to avoid re-embedding on every run
- Replace the Python loop over `scipy.spatial.distance.cosine` with vectorized NumPy matrix multiplication or an ANN index (FAISS / ChromaDB / pgvector)
- Add an `exclude_index` parameter to `get_similar_reviews()` when recommending *other* reviews similar to an existing entry
- Evaluate embedding-based sentiment clustering or rating prediction against the ground-truth `Rating` column
