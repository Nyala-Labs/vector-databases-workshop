# Vector Databases: How Similarity Search Actually Works

A beginner-level, 1-hour workshop where you build a tiny vector database in NumPy, then query a real local Chroma vector database.

## The Idea

A vector database stores vectors. When you ask a question, it turns your query into a vector and finds stored vectors that are closest to it. That is the core of semantic search.

This repo uses a fictional 40-item product catalog in `data/products.json`. The products are small enough to understand by hand but rich enough to show semantic search, metadata filters, updates, deletes, and persistence.

## Setup

1. Create a virtual environment:

```bash
python3 -m venv .venv
```

2. Activate it.

For PowerShell:
```PS
.venv\Scripts\Activate.ps1
```

For bash:

```bash
source .venv/bin/activate
```

After activation, your prompt usually shows `(.venv)`.

3. Install the two dependencies inside the active virtual environment:

```bash
pip install -r requirements.txt
```

4. Run the steps in order:

```bash
python steps/01_similarity_metrics.py
python steps/02_flat_index.py
python steps/03_scaling_problem.py
python steps/04_real_vector_db.py
python steps/05_metadata_and_crud.py
```

Chroma's default embedding function downloads a local ONNX MiniLM model on the first run, around 80 MB. After that, it runs from the local cache and does not require an API key.

## Run Order

| Step | File | What it teaches |
| --- | --- | --- |
| 1 | `steps/01_similarity_metrics.py` | Embeddings, cosine similarity, L2 distance, dot product, normalization. |
| 2 | `steps/02_flat_index.py` | A from-scratch NumPy vector database using brute-force search. |
| 3 | `steps/03_scaling_problem.py` | Why brute force gets slower as collections grow, and why ANN/HNSW exists. |
| 4 | `steps/04_real_vector_db.py` | Chroma in persistent local mode with stable product IDs. |
| 5 | `steps/05_metadata_and_crud.py` | Metadata filtering, update, delete, and persistence. |
| Free play | `app.py` | Interactive product search with optional category and max-price filters. |

## Sample Queries

Try these in `app.py`:

- `something to keep my coffee hot on a hike`
- `comfortable headphones for a noisy flight`
- `organize my suitcase for a weekend trip`
- `make my desk less messy`
- `soft light for reading at night`

## Resetting Chroma

The local Chroma database lives in `./chroma_store/`. It is ignored by git. Delete that folder if you want a completely clean run.

## Next Steps

- Change the product descriptions and see how rankings move.
- Try the same query with and without category filters.
- Compare the NumPy flat index code with the much shorter Chroma code.
- Discuss when exact brute-force search is fine and when an ANN index is worth it.
