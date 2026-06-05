# Facilitator Guide: Vector Databases in 60 Minutes

This workshop is beginner-first. The goal is not to cover every vector database feature. The goal is for learners to see the simple idea underneath: turn text into vectors, compare vectors, then let a real vector database manage the hard parts.

Chroma's default embedding function downloads a local ONNX MiniLM model on the first run. Mention this before the live demo so the first pause does not feel mysterious.

## Run Sheet

| Time | Segment | Files | Goal |
| --- | --- | --- | --- |
| 0-5 min | Big picture | `README.md`, `CHEATSHEET.md` | A vector DB finds stored vectors closest to a query vector. |
| 5-15 min | Similarity metrics | `steps/01_similarity_metrics.py`, `vecdb/metrics.py` | Compare cosine, L2, and dot product with real embeddings. |
| 15-25 min | Flat index from scratch | `steps/02_flat_index.py`, `vecdb/flat_index.py` | Build the smallest useful vector DB in NumPy. |
| 25-35 min | Scaling problem | `steps/03_scaling_problem.py` | Show brute-force time growing with row count. |
| 35-45 min | Real vector DB | `steps/04_real_vector_db.py` | Use Chroma persistent mode and stable IDs. |
| 45-53 min | Metadata and CRUD | `steps/05_metadata_and_crud.py` | Filter, update, delete, and reopen persisted data. |
| 53-60 min | Free play | `app.py` | Let learners search with their own phrases and filters. |

## Suggested Live Commands

```bash
pip install -r requirements.txt
python steps/01_similarity_metrics.py
python steps/02_flat_index.py
python steps/03_scaling_problem.py
python steps/04_real_vector_db.py
python steps/05_metadata_and_crud.py
python app.py
```

## Teaching Notes

For embeddings, use the map analogy: text becomes a point on a meaning map. Similar meanings land near each other even when the words differ.

For cosine similarity, emphasize direction. For L2, emphasize straight-line distance. For dot product, emphasize fast scoring and the importance of normalization.

For brute force, ask learners to predict what happens when the number of rows grows. Then run step 03 and point at the timing table.

For HNSW, keep it visual: a graph with local roads and express roads. The search uses shortcuts to get close quickly, then local links to refine.

For metadata filtering, use shopping language: "Find semantically similar products, but only in this category and under this price."

For persistence, point out that `chroma_store/` is generated local database state. It is intentionally in `.gitignore`.

## Common Questions

**Is this the same as keyword search?**  
No. Keyword search matches words. Vector search matches meaning after text is embedded into vectors.

**Do we always need a vector database?**  
No. A small list plus NumPy is fine for tiny demos. A vector database helps when you need indexing, filtering, updates, deletes, persistence, and scale.

**Does approximate search mean wrong search?**  
Not exactly. It means the system trades a tiny amount of perfect recall for a large speed improvement. Good ANN settings often return results that are close enough for real applications.

**Why no API key?**  
This repo uses Chroma's local default embedding function so the workshop can run without cloud accounts or model-provider setup.

