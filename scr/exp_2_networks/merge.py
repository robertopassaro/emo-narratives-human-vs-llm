#!/usr/bin/env python3

import os
import glob
from pathlib import Path
from collections import defaultdict

import pandas as pd
import networkx as nx

# === CONFIG ===
BASE_DIR = Path("../../results/exp2")
HUMAN_PATTERN = BASE_DIR / "human" / "*_edges.csv"
GPT_PATTERN   = BASE_DIR / "gpt"   / "*_edges.csv"

OUT_HUMAN = BASE_DIR / "network_human_raw.graphml"
OUT_GPT   = BASE_DIR / "network_gpt3-5_raw.graphml"

# Treat networks as UNDIRECTED and aggregate parallel edges by summing weights
UNDIRECTED = True

# Tokens to drop entirely (common nuisances from some pipelines)
DROP_TOKENS = {"", " ", "newline", "\n", "\r", "\t"}

# --- Helpers -----------------------------------------------------------------

def _detect_columns(df):
    """
    Try to detect source/target/weight columns across common variants.
    Returns (src_col, tgt_col, w_col_or_None).
    """
    cols = {c.lower(): c for c in df.columns}

    # common name variants
    src_candidates = ["source", "src", "u", "from"]
    tgt_candidates = ["target", "tgt", "v", "to"]
    w_candidates   = ["weight", "w", "count", "freq"]

    def pick(cands):
        for c in cands:
            if c in cols:
                return cols[c]
        return None

    src = pick(src_candidates)
    tgt = pick(tgt_candidates)
    w   = pick(w_candidates)

    if src is None or tgt is None:
        raise ValueError(
            f"Could not detect source/target columns in CSV. Columns seen: {list(df.columns)}"
        )
    return src, tgt, w


def _load_and_accumulate(pattern, undirected=True):
    """
    Read all CSVs matching 'pattern' and accumulate edge weights into a dict:
    key = (u, v) with lexical order if undirected; value = summed weight.
    """
    files = sorted(glob.glob(str(pattern)))
    if not files:
        print(f"[WARN] No files matched: {pattern}")
    agg = defaultdict(float)

    for fp in files:
        try:
            df = pd.read_csv(fp)
        except Exception as e:
            print(f"[WARN] Skipping {fp}: cannot read CSV ({e})")
            continue

        try:
            src_col, tgt_col, w_col = _detect_columns(df)
        except ValueError as e:
            print(f"[WARN] Skipping {fp}: {e}")
            continue

        # Coerce columns
        df[src_col] = df[src_col].astype(str).str.strip()
        df[tgt_col] = df[tgt_col].astype(str).str.strip()

        if w_col is None:
            df["_weight"] = 1.0
            w_col = "_weight"
        else:
            # Coerce to numeric; invalid -> NaN -> fill 1.0 as a safe default
            df[w_col] = pd.to_numeric(df[w_col], errors="coerce").fillna(1.0)

        # Drop junk tokens and self-loops that arise from empty tokens
        mask_valid = (
            ~df[src_col].str.lower().isin(DROP_TOKENS) &
            ~df[tgt_col].str.lower().isin(DROP_TOKENS)
        )
        df = df.loc[mask_valid]

        # Remove explicit self-loops if they slip in (keep only u!=v)
        df = df.loc[df[src_col] != df[tgt_col]]

        # Accumulate
        for u, v, w in df[[src_col, tgt_col, w_col]].itertuples(index=False):
            if undirected:
                # canonical ordering to avoid double counting
                a, b = (u, v) if u <= v else (v, u)
            else:
                a, b = u, v
            agg[(a, b)] += float(w)

    return agg


def _dict_to_graph(edge_dict, undirected=True):
    G = nx.Graph() if undirected else nx.DiGraph()
    for (u, v), w in edge_dict.items():
        # Add with summed weight
        G.add_edge(u, v, weight=w)
    return G


# --- Main --------------------------------------------------------------------

def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    print("Merging HUMAN edge lists...")
    human_edges = _load_and_accumulate(HUMAN_PATTERN, undirected=UNDIRECTED)
    G_human = _dict_to_graph(human_edges, undirected=UNDIRECTED)
    print(f"  -> HUMAN graph: |V|={G_human.number_of_nodes():,} |E|={G_human.number_of_edges():,}")
    nx.write_graphml(G_human, OUT_HUMAN)
    print(f"Saved: {OUT_HUMAN}")

    print("Merging GPT-3.5 edge lists...")
    gpt_edges = _load_and_accumulate(GPT_PATTERN, undirected=UNDIRECTED)
    G_gpt = _dict_to_graph(gpt_edges, undirected=UNDIRECTED)
    print(f"  -> GPT graph:   |V|={G_gpt.number_of_nodes():,} |E|={G_gpt.number_of_edges():,}")
    nx.write_graphml(G_gpt, OUT_GPT)
    print(f"Saved: {OUT_GPT}")

    print("Done.")


if __name__ == "__main__":
    main()


