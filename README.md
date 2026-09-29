<p align="center">
  <img src="https://img.shields.io/badge/posts-3%2C900-ff9500?style=flat-square&labelColor=0a0a0e" />
  <img src="https://img.shields.io/badge/clusters-98-7b5ea7?style=flat-square&labelColor=0a0a0e" />
  <img src="https://img.shields.io/badge/edges-4%2C595-00bcd4?style=flat-square&labelColor=0a0a0e" />
  <img src="https://img.shields.io/badge/authors-647-4caf50?style=flat-square&labelColor=0a0a0e" />
</p>

# Space Map

### Topologies of Alignment Thought

An interactive 3D knowledge graph that maps the entire [AI Alignment Forum](https://www.alignmentforum.org) corpus — 3,900 posts spanning July 2009 – March 2026 — into a navigable, living topology. Fly through the landscape of AI safety research. See its shape. Understand its structure.

> *"Reading 4,000 papers is impossible. Looking at a map is instant."*

---

## The Problem

The AI Alignment Forum is one of the most important archives of AI safety thinking on the internet. It contains nearly 4,000 posts from 647 researchers — foundational work on corrigibility, deceptive alignment, interpretability, RLHF, agent foundations, and dozens of other sub-fields.

But it's presented as a **chronological list**. A wall of titles. If you're new, you have no idea where to start, what connects to what, or what the big picture looks like. If you're experienced, you still can't see the *shape* of the field.

**AICI Map turns that list into a galaxy.**

---

## What It Does

Every post becomes a **glowing sphere** in 3D space. Posts about similar ideas cluster together — not by tags or categories, but by what they actually *mean* (via sentence embeddings). The result is an organic, emergent topology where:

- **98 research clusters** self-organize from the embeddings
- **4,595 similarity edges** connect closely related posts, including 1,290 that bridge two clusters
- **5 switchable topology views** let you see the data through different lenses
- **Orange impulse particles** flow along edges like neural signals

You can hover to read, click to visit, search to filter, and isolate entire research areas with one click.

---

## The Five Topologies

| View | Question it answers |
|---|---|
| **Semantic Loom** | What does the raw shape of this knowledge look like? |
| **Gravity Wells** | Where does research mass concentrate? |
| **Archipelago** | What are the isolated frontier islands? |
| **Temporal Strata** | How did this field grow over time? |
| **Influence Cartography** | Who are the gravitational centers? |

Each topology rearranges all 3,900 nodes with a smooth 2-second GSAP transition. Same data, different lens.

---

## The Pipeline

This project was built in five phases:

### Phase 1 — Scraping
`scrape_af.py` pulls post metadata from the Alignment Forum GraphQL API: titles, authors, dates, scores, tags, excerpts, word counts, comment counts. **3,900 posts** collected.

### Phase 2 — Embedding & Clustering
`embed_cluster.py` embeds each post (title + tags + first 400 characters) into 768 dimensions with `all-mpnet-base-v2`, running locally. A 3D UMAP reduction provides the spatial coordinates for visualization. It also runs a first HDBSCAN pass on the raw 768d vectors and names those clusters with **gpt-4o** (OpenAI API).

`recluster.py` is a second clustering pass: UMAP reduces the embeddings to 50 dimensions, and HDBSCAN on that space finds **98 clusters**. Leftover noise points are assigned to their nearest cluster. This step is local, with no API calls.

`name_clusters.py` then names the 98 clusters by sending the 15 top-scoring titles in each to **gpt-4o-mini** (OpenAI API).

### Phase 3 — Edge Computation
`recompute_edges.py` computes cosine similarity on the 768d embeddings across the whole corpus. Each post links to its **5 most similar posts** that score at least **0.75**. Edges go both ways, so a post that many others rank highly can have more than 5. The result is **4,595 edges**, and **1,290** of them connect posts in different clusters, linking 294 pairs of clusters. The first version, `generate_edges.py`, used a 0.65 threshold, only linked posts in the same cluster, and had **gpt-4o-mini** label 150 sample edges. 35 of those labels survived into the current edge set.

### Phase 4 — 3D Visualization
`index.html` — a single-file Three.js application:
- **InstancedMesh** renders 3,900 spheres with bioluminescent cluster colors
- **UnrealBloomPass** (strength 1.2, radius 0.4, threshold 0.1) creates the glow
- **Star-field particles** fill the background
- **GSAP** animates topology transitions
- **Glassmorphism UI** for tooltips, panels, and controls

### Phase 5 — Cluster Intelligence Panel
A left sidebar panel showing all 98 clusters with:
- Post counts and density bars
- Top 5 authors per cluster
- SVG temporal sparklines (posts/month over time)
- Click-to-isolate with camera zoom to cluster centroid

### Re-running the pipeline

The scripts pass data to each other through files. The order below is the one their inputs and outputs imply:

```bash
python scrape_af.py        # → af_posts_raw.json
python embed_cluster.py    # → af_embeddings.npy, af_embeddings_3d.npy, af_posts_embedded.json, cluster_names.json  (needs OPENAI_API_KEY)
python generate_edges.py   # → af_edges.json (0.65 threshold, 150 LLM labels)                                     (needs OPENAI_API_KEY)
python recluster.py        # → af_labels.npy, af_posts_embedded.json, cluster_names.json
python name_clusters.py    # → cluster_names.json, af_posts_embedded.json                                          (needs OPENAI_API_KEY)
python recompute_edges.py  # → af_edges.json (0.75 threshold, keeps earlier labels)
```

`af_posts_raw.json` and the `.npy` files are gitignored, so you can't re-run the pipeline from a fresh clone. You would have to scrape again, and UMAP/HDBSCAN won't reproduce exactly the same clusters.

Dependencies: `playwright`, `sentence-transformers`, `umap-learn`, `hdbscan`, `scikit-learn`, `numpy`, `openai`.

---

## Inspiration

The visual aesthetic draws from two sources:

1. **Bioluminescent deep-sea organisms** — the color palette (deep teals, violets, electric blues, warm ambers) and the bloom glow are inspired by creatures that produce their own light in darkness. The metaphor felt right: these are ideas illuminating the dark problem of AI alignment.

2. **[Topologies of Thoughts](https://x.com/)** — a reference visualization of Twitter/X conversations as 3D topology maps. The concept of "topology as interface" — where the *shape* of data is the primary UX — directly inspired the five switchable views.

---

## Quick Start

```bash
# Clone the repo
git clone https://github.com/UhthredB/Spacemap-AISI-Forum.git
cd Spacemap-AISI-Forum

# Serve locally (any static server works)
python3 -m http.server 8080

# Open in browser
open http://localhost:8080
```

No build step. No npm install. No API keys. Just serve and open.

---

## Project Structure

```
├── index.html                  # The entire visualization (single file)
├── GUIDE.md                    # Detailed user guide
├── af_posts_embedded.json      # 3,900 posts with 3D coords + clusters
├── af_edges.json               # 4,595 similarity edges
├── cluster_names.json          # Human-readable cluster labels
├── lib/                        # Three.js r160 + GSAP (local ES modules)
│   ├── three.module.js
│   ├── gsap.min.js
│   ├── controls/OrbitControls.js
│   ├── postprocessing/         # Bloom pipeline
│   └── shaders/                # Bloom shaders
├── scrape_af.py                # Phase 1: Scrape Alignment Forum
├── embed_cluster.py            # Phase 2: Embed + 3D UMAP + first-pass clusters (OpenAI naming)
├── recluster.py                # Phase 2: Re-cluster on UMAP-50d embeddings
├── name_clusters.py            # Phase 2: Name the final clusters (OpenAI gpt-4o-mini)
├── generate_edges.py           # Phase 3: Original edge generation (0.65, OpenAI labels)
└── recompute_edges.py          # Phase 3: Recompute at 0.75 threshold
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Embeddings | `all-mpnet-base-v2` (768d) via `sentence-transformers` |
| Dimensionality reduction | UMAP (50d for clustering, 3d for viz) |
| Clustering | HDBSCAN |
| Cluster / edge labels | OpenAI gpt-4o-mini (gpt-4o for first-pass names) |
| Similarity | Cosine similarity on 768d embeddings, top-5 neighbours ≥ 0.75 |
| 3D rendering | Three.js r160 (ES modules, local) |
| Post-processing | UnrealBloomPass |
| Animations | GSAP |
| Data format | JSON (no database) |
| Serving | Any static HTTP server |

---

## Features at a Glance

- 🔮 **3,900 nodes** with bioluminescent cluster colors and bloom glow
- 🕸️ **4,595 edges** with orange impulse particles flowing along them. Edges between two clusters fade from one cluster's color to the other's
- 🔄 **5 topology views** with smooth 2s transitions
- 🔍 **Search** that highlights matches and dims everything else, across titles, authors, and tags
- 📊 **Cluster Intelligence Panel** with sparklines, density, top authors
- 🎯 **Click-to-isolate** any cluster with camera zoom
- 📅 **Timeline scrubber** to watch the field grow chronologically
- 🎛️ **Filters** for cluster, date range, and minimum score
- 💡 **"wtf" button** — an ELI5 explainer modal for first-time visitors
- ⚡ **Zero dependencies** to run — just `python3 -m http.server`

---

## Data Notes

- All data was scraped from the public Alignment Forum API. The snapshot's newest post is from 2026-03-10.
- Embeddings were generated **locally** with `sentence-transformers`
- Cluster names and the 38 edge labels were generated with the **OpenAI API** from each cluster's top-scoring titles. The LLM gave several clusters the same name (for example, eight are called "Interpretability (ML & AI)"). The map tells them apart by adding each cluster's most common distinguishing tag, e.g. "Interpretability (ML & AI) · Superposition"
- The `.npy` embedding files (~16MB) are gitignored — only the processed JSONs are in the repo
- The 0.75 cosine-similarity edge threshold balances signal (meaningful connections) against density (not overwhelming the graph). Edges ignore cluster boundaries. At ≥ 0.75 there are more similar pairs *across* clusters (6,476) than within them (5,665), so a within-cluster-only graph would hide most of the connections.

---

## License

MIT

---

</p>
