"""
Phase 3: Compute similarity edges across the whole corpus.
- Each post links to its 5 most similar posts, if cosine similarity >= 0.75
- Edges are undirected (union of each post's top-5), so popular posts can have more than 5
- Clusters are ignored, so edges can bridge clusters
- Preserves existing edge labels where source/target pairs match
- No API calls required.
"""
import json, numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

THRESHOLD = 0.75
TOP_K = 5

print("=" * 60)
print("RECOMPUTE EDGES: Phase 3 (local only, zero API cost)")
print("=" * 60)

# Step 1: Load data
print("\n[1/3] Loading data...")
posts = json.loads(Path("af_posts_embedded.json").read_text())
embeddings = np.load("af_embeddings.npy")
assert len(posts) == len(embeddings), "af_posts_embedded.json and af_embeddings.npy are out of sync"

# Load old edges to preserve labels
old_edges = json.loads(Path("af_edges.json").read_text())
old_label_map = {}
for e in old_edges:
    if e.get("label"):
        key = tuple(sorted([e["source_id"], e["target_id"]]))
        old_label_map[key] = e["label"]
print(f"  Posts: {len(posts)}")
print(f"  Old labeled edges to preserve: {len(old_label_map)}")

# Step 2: Compute edges
print(f"\n[2/3] Computing edges (threshold={THRESHOLD}, top-{TOP_K} per post, all clusters)...")
sims = cosine_similarity(embeddings)
np.fill_diagonal(sims, -1)
top = np.argsort(-sims, axis=1)[:, :TOP_K]

pairs = set()
for i in range(len(posts)):
    for j in top[i]:
        if sims[i, j] >= THRESHOLD:
            pairs.add((min(i, int(j)), max(i, int(j))))

edges = []
for i, j in sorted(pairs):
    src_id, tgt_id = posts[i]["id"], posts[j]["id"]
    edges.append({
        "source_id": src_id,
        "target_id": tgt_id,
        "weight": float(sims[i, j]),
        "label": old_label_map.get(tuple(sorted([src_id, tgt_id])), "")
    })

cross = sum(1 for i, j in pairs if posts[i]["cluster_id"] != posts[j]["cluster_id"])
preserved = sum(1 for e in edges if e["label"])
print(f"  Total edges: {len(edges)}")
print(f"  Cross-cluster edges: {cross}")
print(f"  Preserved labels: {preserved}")

# Step 3: Save
print("\n[3/3] Saving af_edges.json...")
Path("af_edges.json").write_text(json.dumps(edges, indent=2, ensure_ascii=False))

print("\n" + "=" * 60)
print("Phase 3 COMPLETE")
print(f"  Edges: {len(edges)} ({cross} cross-cluster)")
print(f"  Labels preserved: {preserved}")
print("  Output: af_edges.json")
print("=" * 60)
