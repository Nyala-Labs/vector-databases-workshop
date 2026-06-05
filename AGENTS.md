# AGENTS.md — Vector Databases Workshop (build spec + conventions)

> Codex: read this fully before doing anything. This file is BOTH the build
> instructions for this repo AND the conventions to follow while building it.
> When the repo is built and working, the "BUILD TASK" section can be deleted;
> the rest stays as ongoing guidance.

## 1. What we're building

A **beginner-level, 1-hour workshop** repo titled *"Vector Databases: How
Similarity Search Actually Works"*. The learner has probably heard "embeddings"
and "vector DB" but has never built one. By the end they will (a) understand
what a vector database does and why it exists, and (b) have queried a real one.

The teaching arc, in order:
1. A vector DB's whole job: given a query vector, find the stored vectors
   closest to it. Show distance/similarity metrics.
2. Build a tiny vector DB from scratch in NumPy (brute-force "flat" search).
3. Show why brute force doesn't scale, and introduce Approximate Nearest
   Neighbor (ANN) / HNSW as the fix.
4. Use a REAL vector database (Chroma) and see how little code it takes.
5. The features that make a vector DB more than an array: metadata filtering,
   update/delete, and persistence.

## 2. Teaching philosophy (do not skip)

- Audience is a **complete beginner**. Optimize every choice for "simple and
  fast to run," not for production realism. One `pip install`, no servers, no
  API keys, no cloud accounts.
- **Over-explain the hard concepts.** Whenever a concept below appears, add a
  multi-line comment block (5-15 lines) in plain English with a concrete
  analogy before the code that uses it. Hard concepts requiring elaborate
  explanation: what a vector/embedding is; cosine vs. Euclidean (L2) vs. dot
  product and when each is used; why we normalize vectors; brute-force vs.
  approximate search; HNSW (use the "navigable small-world graph / skip-list of
  shortcuts" intuition); what an "index" is; metadata filtering; persistence.
- Comments teach the *why*, not just the *what*. Assume the reader is reading
  the source as the primary learning material.
- Prefer clarity over cleverness. No one-letter variables. Type hints where they
  aid understanding. Each script must be runnable on its own, top to bottom.

## 3. Tech stack & HARD constraints

- Python 3.10+.
- Dependencies are **exactly**: `chromadb`, `numpy`. Nothing else. No
  LangChain, no LlamaIndex, no sentence-transformers, no torch, no FastAPI.
- **No API keys anywhere.** Use Chroma's built-in default embedding function
  (local ONNX MiniLM model). It downloads once on first run (~80 MB) and then
  works fully offline — call out this first-run download in the README and guide.
- For the from-scratch NumPy sections, get vectors by calling Chroma's default
  embedding function directly
  (`chromadb.utils.embedding_functions.DefaultEmbeddingFunction()`), so the repo
  needs no second embedding dependency.
- Real vector DB = **Chroma**, used in **persistent local** mode
  (`chromadb.PersistentClient(path="./chroma_store")`). No client/server, no
  Docker.
- Keep total run time tiny. The synthetic scale test in step 3 must cap at a
  size that runs in a few seconds on a laptop.

## 4. Seed data (already provided — DO NOT regenerate)

Use the existing `data/products.json`. It is a fictional 40-item product catalog;
each item has: `id`, `name`, `description`, `category`, `price`, `rating`. It is
designed so that semantic queries (e.g. "something to keep my coffee hot on a
hike") match the right product, and so `category`/`price` support metadata
filtering. If the file is missing, recreate it with ~40 fictional items in that
exact schema across categories like Kitchen, Outdoor, Office, Audio, Fitness,
Travel, Home — but assume it exists.

## 5. BUILD TASK — exact file tree to produce

```
vecdb-workshop/
├── data/products.json        # provided; load, don't regenerate
├── vecdb/
│   ├── __init__.py
│   ├── data.py               # load products.json -> list of dicts; build the
│   │                         #   "document" string we embed (name + description)
│   ├── metrics.py            # cosine, euclidean (L2), dot product, + normalize.
│   │                         #   Pure NumPy. HEAVILY commented (this is core).
│   └── flat_index.py         # a from-scratch "vector DB": store vectors, search
│   │                         #   top-k by a chosen metric (brute force). Commented.
├── steps/
│   ├── 01_similarity_metrics.py  # embed a few phrases; print cosine vs L2 vs dot;
│   │                             #   show "leave" ~ "time off", far from "battery".
│   │                             #   Explain what each metric means and when to use it.
│   ├── 02_flat_index.py          # build FlatIndex over the 40 products; run a
│   │                             #   semantic query; print top-k with scores.
│   ├── 03_scaling_problem.py     # duplicate the catalog up to ~50k rows; time a
│   │                             #   brute-force query as N grows; print the table.
│   │                             #   Then explain ANN + HNSW intuition + the
│   │                             #   speed-vs-recall trade-off in a comment block.
│   ├── 04_real_vector_db.py      # Chroma: PersistentClient, create_collection,
│   │                             #   add(products) (Chroma auto-embeds), query().
│   │                             #   Explain Chroma uses HNSW under the hood.
│   └── 05_metadata_and_crud.py   # query with where={"category": "..."} and price
│                                 #   filters; update one item; delete one; reopen
│                                 #   the client to prove data persisted to disk.
├── app.py                    # interactive REPL: type a query, optional category
│                             #   and max-price filter, get ranked results from Chroma.
├── requirements.txt          # chromadb, numpy
├── .gitignore                # __pycache__/, chroma_store/, .venv/
├── README.md                 # one-line idea, the pipeline, setup (3 steps),
│                             #   run order table, sample queries, "next steps".
├── WORKSHOP_GUIDE.md         # minute-by-minute 60-minute facilitator runsheet
│                             #   mapped to the 5 steps + free play; common Qs.
└── CHEATSHEET.md             # plain-English glossary; vector DB vs plain array;
                              #   cosine vs L2 vs dot quick-pick; when you need a
                              #   vector DB vs. when a list is fine.
```

## 6. Behavioral requirements / acceptance criteria

- `pip install -r requirements.txt` then running steps 01→05 in order all succeed
  on a fresh machine with no API key.
- Step 01 runs using only the local embedding model (first run downloads it).
- Step 02 returns obviously-relevant products for a natural-language query that
  shares NO keywords with the product name (proves semantic search).
- Step 03 prints a small timing table showing query time growing with N, and a
  comment explaining why ANN exists.
- Step 04 reaches the same kind of results as step 02 but via Chroma in far less
  code; rerunning it does not duplicate data (use get_or_create + stable ids).
- Step 05 demonstrates filtered query, update, delete, AND persistence across a
  fresh client object.
- `app.py` runs an interactive loop and exits cleanly on "quit".
- Every file listed in section 5 exists and is non-empty.

## 7. Conventions while coding

- Put runnable scripts behind `if __name__ == "__main__":`.
- Steps import from the `vecdb` package; add the repo root to `sys.path` at the
  top of each step script so `python steps/0X_*.py` works from the repo root.
- Use f-strings, `pathlib`, and `json` from the stdlib.
- Keep Chroma's persisted data in `./chroma_store/` (gitignored).
- Do not add tests, CI, Dockerfiles, or extra tooling — it's a teaching repo.
- After building, run all five steps and `app.py` once and fix anything that
  errors before reporting done.