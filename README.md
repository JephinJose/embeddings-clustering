# Embeddings Clustering

Embeds a set of news headlines with `sentence-transformers`, clusters them with k-means, and projects the result to 2D with UMAP so you can see the groupings.

## Screenshot

![Headline clusters](screenshots/clusters.png)

## Setup

```bash
pip install -r requirements.txt
jupyter lab
```

Open `cluster.ipynb` and run all cells.

## What it does

1. Encodes 101 headlines with `all-MiniLM-L6-v2` (fast, 384-dim, runs on CPU)
2. Tries k from 3 to 11 and picks the one with the best silhouette score
3. Projects the embeddings to 2D with UMAP, colored by cluster
4. Prints sample headlines from each cluster as a sanity check
5. Runs a couple of quick semantic search queries over the same embeddings

## Verified working

Ran end to end with real headline data. Best k came out to 3, with clusters roughly along the lines of hardware/science announcements, general tech/business news, and a smaller mixed group. Semantic search for "new AI model release" correctly surfaced SDXL, Meteor Lake's on-chip NPU, and the EU AI Act as top matches.

## Notes

- `all-MiniLM-L6-v2` runs in seconds on CPU, no GPU needed
- UMAP works better than t-SNE here: faster, and preserves more of the global structure
- Uses cosine similarity for the embeddings, not euclidean distance
