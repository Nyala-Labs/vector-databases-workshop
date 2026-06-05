# Vector Databases Cheat Sheet

## Plain-English Glossary

**Vector**  
A list of numbers. In this workshop, a vector represents the meaning of some text.

**Embedding**  
The vector produced by an embedding model. Similar text should produce vectors that point near each other in meaning space.

**Similarity search**  
Given one query vector, find stored vectors that are closest or most similar.

**Vector database**  
A database built for storing vectors and searching nearest neighbors. Real vector databases also manage metadata, filtering, updates, deletes, and persistence.

**Index**  
A helper structure that makes search faster. A flat index checks every vector. An ANN index uses shortcuts.

**ANN**  
Approximate Nearest Neighbor. A faster search method that usually finds nearly the same results without scanning everything.

**HNSW**  
Hierarchical Navigable Small World. A graph-based ANN index. Think of local roads plus express roads through a map of vectors.

**Metadata**  
Structured facts stored beside a vector, such as category, price, rating, or product ID.

**Persistence**  
Saving the database to disk so it is still there after Python exits.

## Vector DB vs Plain Array

Use a plain NumPy array when:

- You have a tiny dataset.
- You want to teach or prototype the math.
- You do not need updates, deletes, filtering, or persistence.

Use a vector database when:

- The dataset is large enough that brute force is slow.
- You need metadata filters like category or price.
- You need stable IDs, updates, deletes, and stored collections.
- You want the index to survive after the program exits.

## Metric Quick Pick

| Metric | Higher or lower is better? | Good beginner use |
| --- | --- | --- |
| Cosine similarity | Higher is better | Text embeddings and semantic search. |
| Euclidean / L2 distance | Lower is better | Physical distance intuition or normalized vector spaces. |
| Dot product | Higher is better | Fast scoring, especially with normalized vectors. |

## The Whole Pipeline

1. Start with text, such as a product description.
2. Use an embedding model to turn the text into a vector.
3. Store the vector, ID, document text, and metadata.
4. Embed the user's query into another vector.
5. Find stored vectors closest to the query vector.
6. Return the original product records for the best matches.

