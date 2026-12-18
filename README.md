# E-Commerce Review Embeddings — Semantic Search & Similarity Analysis

![Women's Clothing Banner](images/clothing.jpg)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Gemini](https://img.shields.io/badge/Gemini-gemini--embedding--001-4285F4)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

An AI engineering portfolio project that turns raw customer feedback into dense semantic vectors using Google Gemini's **`gemini-embedding-001`** model (via Gemini's **OpenAI-compatible endpoint**), projects them into 2D with **t-SNE**, and supports **concept-based semantic search** and **review similarity lookup** using cosine distance.

---

## Overview

Keyword search misses customer feedback that expresses the same idea in different words (e.g., searching for `"fit"` should surface reviews about sizing, silhouette, and drape even when phrasing varies). This project embeds **Women's Clothing E-Commerce reviews** (958 non-empty reviews out of 1,000 rows) into a shared vector space to uncover semantic relationships, explore rating clusters visually, and retrieve relevant customer feedback.

### Key AI Engineering Concepts Demonstrated
- **Provider-portable client setup** using the `openai` SDK pointed at Gemini's official OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`)
- **Chunked batch embedding generation** (`batch_size=100`) using `gemini-embedding-001`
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
├── review_embeddings_analysis.ipynb             # Fully commented end-to-end notebook
├── requirements.txt                             # Python dependencies
├── .env.example                                 # Environment variable template (GEMINI_API_KEY)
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

### 3. Configure your Gemini API key

Copy `.env.example` to `.env` and add your Google AI Studio Gemini API key (never commit `.env` to Git):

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

Run the cells sequentially from top to bottom. Embeddings are generated in safe chunks of 100 reviews per API request.

---

## Example Output

From the original baseline run (prior to switching the endpoint to Gemini) searching for the concept **`"fit"`** using cosine distance:

> `"Nice fit and flare style, not clingy at all. i got the grey color, petite large, fits perfect. will wear with tights/boots or booties. lots of color options to accessorize with."`

> *Note:* Re-run the notebook with your `GEMINI_API_KEY` to generate fresh `gemini-embedding-001` vectors, outputs, and the updated rating-colored t-SNE plot.

---

## Engineering Notes & Design Decisions

- **OpenAI-compatible Gemini endpoint:** Pointing `OpenAI(api_key=..., base_url="https://generativelanguage.googleapis.com/v1beta/openai/")` lets you switch providers with a minimal client change without rewriting downstream logic.
- **Chunked batching (`batch_size=100`):** Splits the 958 reviews into smaller batches to stay safely within per-request limits on Gemini's endpoint while avoiding 958 individual round-trips.
- **Filtered missing review text:** The 42 empty/null rows are dropped (with `reset_index(drop=True)`) prior to embedding so the pipeline neither embeds literal `"nan"` strings nor sends invalid empty strings to the API, while keeping ratings aligned with the 958 embedded vectors.
- **Matplotlib `$` escaping:** Review text contains price strings with `$` signs, which matplotlib treats as LaTeX math delimiters during annotation; replacing `$` with `\$` prevents rendering crashes.
- **Readable t-SNE visualization:** Annotating all full-length review strings on a single chart creates an unreadable wall of overlapping text. The notebook colors points by `Rating` and offers an optional `NUM_SAMPLE_ANNOTATIONS` toggle for truncated spot-checks.
- **Self-match awareness:** The sample similarity query (`"Absolutely wonderful - silky and sexy and comfortable"`) exists as row 0 in the dataset, so its #1 match has cosine distance ≈ 0.0 unless excluded.
- **Unused starter artifacts excluded:** The original DataLab workspace included a pre-populated `chroma/` directory and a `pysqlite3` shim that were not used by the analysis code. They are excluded via `.gitignore` to keep the repo focused and reproducible.

---

## Potential Next Steps

- Persist generated embeddings (e.g., `.npy`, Parquet, or ChromaDB) to avoid re-embedding on every run
- Replace the Python loop over `scipy.spatial.distance.cosine` with vectorized NumPy matrix multiplication or an ANN index (FAISS / ChromaDB / pgvector)
- Add an `exclude_index` parameter to `get_similar_reviews()` when recommending *other* reviews similar to an existing entry
- Evaluate embedding-based sentiment clustering or rating prediction against the ground-truth `Rating` column
