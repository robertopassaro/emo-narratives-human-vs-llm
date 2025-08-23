#!/usr/bin/env python3
"""
Observed (weighted & unweighted) metrics + micro‑canonical configuration model nulls (unweighted)
— FAST, EDGE‑SWAP, PARALLEL VERSION —

Implements the requested approach:
1) Build ONE simple graph for the observed degree sequence (VL/Havel–Hakimi).
2) Generate nulls by **degree‑preserving edge swaps** (Maslov–Sneppen) in **igraph**:
   - burn‑in ~ 2.5×m swaps, then between‑sample ~ 0.5×m swaps.
3) Use **sampled ASPL in igraph** (on the GCC) for speed; clustering via igraph.
4) Parallelize by **batching nulls per worker**; parent prints progress per batch.

Edge cutoff is applied as: keep edges with weight >= CUTOFF.
"""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import ceil
import time
import os
import random
import math
import numpy as np
import pandas as pd
import networkx as nx
import igraph as ig
import leidenalg

# ========= SETTINGS =========
GRAPH_HUMAN = Path("../../results/exp2/network_human_raw.graphml")
GRAPH_GPT   = Path("../../results/exp2/network_gpt3-5_raw.graphml")
OUTDIR      = Path("../../results/exp2")

CUTOFF      = 2.0
RESOLUTION  = 0.1
N_NULLS     = 1000
SEED        = 42
MAX_WORKERS = min(N_NULLS, max(4, (os.cpu_count() or 8) - 4))

# Edge-swap knobs (micro-canonical on simple graphs)
BURNIN_MULT   = 2.5
BETWEEN_MULT  = 0.5
BATCH_SIZE    = 5

# ASPL sampling controls
ASPL_SAMPLE_FRAC_W_OBS = 1.0
ASPL_SAMPLE_FRAC_U_OBS = 1.0
ASPL_SAMPLE_FRAC_U_NULL = 1.0
ASPL_MIN_SOURCES        = 25
ASPL_MAX_SOURCES        = 100

NULL_INCLUDE_COMMUNITY  = False
# ============================

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

# ---------- Helpers ----------
def assert_exists(p: Path, what: str):
    if not p.exists():
        raise FileNotFoundError(f"{what} not found at: {p}")

def apply_edge_cutoff(G_in: nx.Graph, cutoff: float) -> nx.Graph:
    H = nx.Graph()
    H.add_nodes_from(G_in.nodes(data=True))
    for u, v, d in G_in.edges(data=True):
        w = float(d.get("weight", 1.0))
        if w >= cutoff:
            H.add_edge(u, v, weight=w)
    H.remove_edges_from(nx.selfloop_edges(H))
    return H

def to_igraph_from_nx(G: nx.Graph, weighted: bool) -> ig.Graph:
    node_list = list(G.nodes())
    idx = {n: i for i, n in enumerate(node_list)}
    g = ig.Graph(n=len(node_list), directed=False)
    g.vs["name"] = node_list
    if G.number_of_edges():
        edges = []
        weights = []
        for u, v, d in G.edges(data=True):
            edges.append((idx[u], idx[v]))
            if weighted:
                w = float(d.get("weight", 1.0))
                weights.append(w if w > 0.0 else 1e-12)
        g.add_edges(edges)
        if weighted:
            g.es["weight"] = weights
    g.simplify(multiple=False, loops=True, combine_edges=None)
    return g

def giant_ig(g: ig.Graph) -> ig.Graph:
    comps = g.connected_components()
    return comps.giant()

def density_from_NE(n: int, e: int) -> float:
    return (2.0 * e) / (n * (n - 1.0)) if n > 1 else 0.0

def clustering_weighted_nx(G: nx.Graph) -> float:
    return nx.average_clustering(G, weight="weight")

def aspl_inverse_weight_igraph(g_w: ig.Graph, sample_frac: float, rng_seed: int) -> float:
    if g_w.vcount() == 0 or g_w.ecount() == 0:
        return float("nan")
    giant = giant_ig(g_w)
    if giant.vcount() < 2 or giant.ecount() == 0:
        return float("nan")
    lengths = [1.0 / max(float(w), 1e-12) for w in (giant.es["weight"] if "weight" in giant.es.attributes() else [1.0]*giant.ecount())]
    sample_frac = max(0.0, min(1.0, sample_frac))
    if 0.0 < sample_frac < 1.0:
        import random as _r
        _r.seed(rng_seed)
        k = int(max(ASPL_MIN_SOURCES, min(ASPL_MAX_SOURCES, sample_frac * giant.vcount())))
        if k >= giant.vcount():
            return giant.average_path_length(directed=False, weights=lengths, unconn=False)
        sources = _r.sample(range(giant.vcount()), k)
        dists = []
        for s in sources:
            sp = giant.shortest_paths_dijkstra(source=s, weights=lengths)[0]
            dists.extend([d for d in sp if math.isfinite(d) and d > 0.0])
        return float(np.mean(dists)) if dists else float("nan")
    return giant.average_path_length(directed=False, weights=lengths, unconn=False)

def cpm_quality_igraph(g: ig.Graph, resolution: float, use_weights: bool) -> float:
    part = leidenalg.find_partition(
        g, leidenalg.CPMVertexPartition,
        resolution_parameter=resolution,
        weights=("weight" if use_weights and "weight" in g.es.attributes() else None)
    )
    return float(part.quality())

def modularity_louvain_igraph(g: ig.Graph, weighted: bool) -> float:
    gi = giant_ig(g)
    cl = gi.community_multilevel(weights=("weight" if weighted and "weight" in gi.es.attributes() else None))
    return float(gi.modularity(cl.membership, weights=("weight" if weighted and "weight" in gi.es.attributes() else None)))

def clustering_unweighted_ig(g: ig.Graph) -> float:
    return float(g.transitivity_avglocal_undirected()) if g.ecount() > 0 else float("nan")

def aspl_unweighted_sample_igraph(
    g_u: ig.Graph,
    sample_frac: float,
    seed: int,
    min_sources: int = ASPL_MIN_SOURCES,
    max_sources: int = ASPL_MAX_SOURCES,
) -> float:
    gi = giant_ig(g_u)
    if gi.vcount() < 2 or gi.ecount() == 0:
        return float("nan")
    sample_frac = max(0.0, min(1.0, sample_frac))
    k = int(max(min_sources, min(max_sources, sample_frac * gi.vcount())))
    if k >= gi.vcount():
        return gi.average_path_length(directed=False, unconn=False)
    import random as _r
    _r.seed(seed)
    sources = _r.sample(range(gi.vcount()), k)
    dists = []
    for s in sources:
        row = gi.shortest_paths_dijkstra(source=s, weights=None)[0]
        dists.extend(d for d in row if math.isfinite(d) and d > 0.0)
    return float(np.mean(dists)) if dists else float("nan")

# ---- Edge-swap utilities ----
def _igraph_simple_degree_graph(deg_seq: list[int], seed: int) -> ig.Graph:
    """Create one simple graph with the given degree sequence (prefer igraph VL, fallback to NX HH)."""
    import random as pyrand
    pyrand.seed(seed)
    np.random.seed(seed)
    try:
        g = ig.Graph.Degree_Sequence(deg_seq, method="vl")
        g.simplify(multiple=False, loops=True, combine_edges=None)
        return g
    except Exception:
        Gnx = nx.havel_hakimi_graph(deg_seq)
        Gnx.remove_edges_from(nx.selfloop_edges(Gnx))
        return to_igraph_from_nx(Gnx, weighted=False)


def _rewire_simple_inplace(g: ig.Graph, n_swaps: int, seed: int) -> None:
    if n_swaps <= 0 or g.ecount() == 0:
        return
    import random as pyrand
    pyrand.seed(seed)
    np.random.seed(seed)
    try:
        g.rewire(n=n_swaps, mode="simple")
        return
    except Exception:
        pass
    try:
        g.rewire(n_swaps)
        return
    except Exception:
        pass
    try:
        p = min(1.0, n_swaps / max(1, g.ecount()))
        g.rewire(p)
        g.simplify(multiple=False, loops=True, combine_edges=None)
    except Exception as e:
        raise RuntimeError(f"igraph rewiring unsupported in this environment: {e}")

def modularity_like_observed(g: ig.Graph, weighted: bool) -> float:
    """Compute Louvain modularity on the giant component, same as observed graphs."""
    return modularity_louvain_igraph(g, weighted=weighted)

# ---------- Pipeline ----------
def observed_metrics_for(G_raw: nx.Graph, label: str):
    print(f"[INFO] Computing observed metrics for {label} (weighted & unweighted)...")
    g_w = to_igraph_from_nx(G_raw, weighted=True)
    g_u = to_igraph_from_nx(G_raw, weighted=False)

    n, e = G_raw.number_of_nodes(), G_raw.number_of_edges()
    dens = density_from_NE(n, e)

    obs_w = dict(
        network=label, version="weighted",
        n_nodes=n, n_edges=e, density=dens,
        avg_clustering=clustering_weighted_nx(G_raw),
        avg_shortest_path=aspl_inverse_weight_igraph(g_w, ASPL_SAMPLE_FRAC_W_OBS, SEED),
        cpm_quality=cpm_quality_igraph(g_w, RESOLUTION, use_weights=True),
        modularity=modularity_louvain_igraph(g_w, weighted=True)
    )
    if 0.0 < ASPL_SAMPLE_FRAC_U_OBS < 1.0:
        aspl_u = aspl_unweighted_sample_igraph(g_u, ASPL_SAMPLE_FRAC_U_OBS, SEED)
    else:
        gi0 = giant_ig(g_u)
        aspl_u = gi0.average_path_length(directed=False, unconn=False) if gi0.vcount() >= 2 and gi0.ecount() > 0 else float("nan")

    obs_u = dict(
        network=label, version="unweighted",
        n_nodes=n, n_edges=e, density=dens,
        avg_clustering=clustering_unweighted_ig(g_u),
        avg_shortest_path=aspl_u,
        cpm_quality=cpm_quality_igraph(g_u, RESOLUTION, use_weights=False),
        modularity=modularity_louvain_igraph(g_u, weighted=False)
    )
    print(f"[DONE] Metrics computed for {label}")
    return obs_w, obs_u

# ---------- Nulls via edge-swaps (parallel, batched) ----------
def _edge_swap_batch_worker(args) -> list[dict]:
    deg_seq, batch_size, burnin_mult, between_mult, seed = args
    g = _igraph_simple_degree_graph(deg_seq, seed)
    m = g.ecount()
    burnin_swaps = int(max(1, burnin_mult * m))
    between_swaps = int(max(1, between_mult * m))

    _rewire_simple_inplace(g, burnin_swaps, seed)

    out: list[dict] = []
    for j in range(batch_size):
        if j > 0:
            _rewire_simple_inplace(g, between_swaps, seed + j)

        n = g.vcount(); e = g.ecount()
        dens = density_from_NE(n, e)
        clus = clustering_unweighted_ig(g)
        aspl = aspl_unweighted_sample_igraph(g, ASPL_SAMPLE_FRAC_U_NULL, seed + j)

        row = dict(n_nodes=n, n_edges=e, density=dens,
                   avg_clustering=clus, avg_shortest_path=aspl)
        if NULL_INCLUDE_COMMUNITY:
            row.update({
                "cpm_quality": cpm_quality_igraph(g, RESOLUTION, use_weights=False),
                "modularity": modularity_louvain_igraph(g, weighted=False),
            })
        out.append(row)
    return out

def run_nulls_unweighted_edge_swaps(G_obs: nx.Graph, label: str) -> pd.DataFrame:
    """
    Independent-draw nulls (SYNC):
      - For each of N_NULLS, rebuild a fresh degree-sequence graph,
      - Burn-in edge swaps,
      - Compute UNWEIGHTED metrics + Louvain modularity (same as observed),
        and (optionally) CPM quality if NULL_INCLUDE_COMMUNITY is True.
    """
    print(f"[INFO] Running {N_NULLS} micro-canonical null draws for {label} (independent, SYNC)…")

    deg_seq = [d for _, d in G_obs.degree()]
    rows: list[dict] = []

    t0 = time.time()
    for j in range(N_NULLS):
        seed_j = SEED + 10000 + j

        # 1) Fresh simple graph with the same degree sequence
        try:
            g = _igraph_simple_degree_graph(deg_seq, seed_j)
        except Exception as e:
            print(f"  [WARN] Could not construct degree-sequence graph at j={j}: {e}")
            continue

        m = g.ecount()
        burnin_swaps = int(max(1, BURNIN_MULT * m))

        # 2) Burn-in (degree-preserving edge swaps)
        try:
            _rewire_simple_inplace(g, burnin_swaps, seed_j)
        except Exception as e:
            print(f"  [WARN] Burn-in rewiring failed at j={j}: {e}")

        # 3) Metrics (UNWEIGHTED, + modularity same as observed)
        n = g.vcount(); e = g.ecount()
        dens = density_from_NE(n, e)
        clus = clustering_unweighted_ig(g)
        aspl = aspl_unweighted_sample_igraph(
            g, ASPL_SAMPLE_FRAC_U_NULL, seed_j,
            min_sources=ASPL_MIN_SOURCES, max_sources=ASPL_MAX_SOURCES
        )
        # Louvain modularity on GCC, unweighted (same as observed-unweighted path)
        mod  = modularity_like_observed(g, weighted=False)

        row = dict(
            n_nodes=n, n_edges=e, density=dens,
            avg_clustering=clus, avg_shortest_path=aspl,
            modularity=mod
        )

        if NULL_INCLUDE_COMMUNITY:
            try:
                row["cpm_quality"] = cpm_quality_igraph(g, RESOLUTION, use_weights=False)
            except Exception as e:
                print(f"  [WARN] CPM quality failed at j={j}: {e}")

        rows.append(row)

        # Progress
        elapsed = time.time() - t0
        print(f"  [NULL][indep] {label}: {j+1}/{N_NULLS} done — elapsed {elapsed:5.1f}s")

    print(f"[DONE] Null model draws complete for {label} (total {time.time()-t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.insert(0, "network", label)
    df.insert(1, "model", "microcanonical_edge_swaps_independent")
    return df



def main():
    assert_exists(GRAPH_HUMAN, "Human GraphML")
    assert_exists(GRAPH_GPT,   "GPT-3.5 GraphML")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED)

    print("[LOAD] Reading graphs...")
    Gh_raw = nx.Graph(nx.read_graphml(GRAPH_HUMAN))
    Gg_raw = nx.Graph(nx.read_graphml(GRAPH_GPT))
    Gh_raw.remove_edges_from(nx.selfloop_edges(Gh_raw))
    Gg_raw.remove_edges_from(nx.selfloop_edges(Gg_raw))

    print(f"[CUT ] Applying edge cutoff >= {CUTOFF}")
    Gh_cut = apply_edge_cutoff(Gh_raw, CUTOFF)
    Gg_cut = apply_edge_cutoff(Gg_raw, CUTOFF)

    h_w, h_u = observed_metrics_for(Gh_cut, "human")
    g_w, g_u = observed_metrics_for(Gg_cut, "gpt-3.5")

    observed_df = pd.DataFrame([h_w, h_u, g_w, g_u])
    observed_df.to_csv(OUTDIR / "observed_metrics.csv", index=False)
    print(f"[SAVE] Observed metrics saved to: {OUTDIR / 'observed_metrics.csv'}")

    null_h = run_nulls_unweighted_edge_swaps(Gh_cut, "human")
    null_g = run_nulls_unweighted_edge_swaps(Gg_cut, "gpt-3.5")

    null_df = pd.concat([null_h, null_g], ignore_index=True)
    null_df.to_csv(OUTDIR / "null_draws.csv", index=False)
    print(f"[SAVE] Null draws saved to: {OUTDIR / 'null_draws.csv'}")

    print("[ALL DONE]")

if __name__ == "__main__":
    main()