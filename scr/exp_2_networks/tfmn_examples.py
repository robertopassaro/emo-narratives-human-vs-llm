import sys
from pathlib import Path
from typing import List, Optional
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

try:
    from emoatlas import EmoScores
except Exception as e:
    print("ERROR: Could not import EmoAtlas (emoatlas). Install with: pip install emoatlas")
    print("Details:", e)
    sys.exit(1)

# =====================
# CONFIG
# =====================
# The CSV has columns: 'prompt', 'human', 'gpt-3.5' (one row = one pair)
CSV_PATH = "../../results/exp2/1000_stories.csv"
TARGET_PAIRS = 20        # number of qualifying pairs you want to SAVE
SCAN_LIMIT = None          # None = scan whole CSV; or set an int to cap how many pairs to scan
OUT_DIR = Path("../../results/semantic_frames_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Edge-list folders (where pair edge CSVs live)
EDGES_DIR_HUMAN = Path("../../results/exp2/human")
EDGES_DIR_GPT = Path("../../results/exp2/gpt")

EMO_LANGUAGE = "english"
DRAW_KW = dict(
    alpha_syntactic=0.4,
    alpha_hypernyms=0.0,
    alpha_synonyms=0.0,
    thickness=2,
)
PROMPT_SNIPPET_LEN = 40  # characters used in filename
# Fallback rendering control
MAX_EDGES_DRAW = 800  # cap edges for readability/performance when using NetworkX fallback

# Only draw pairs with small edge lists (fast & readable)
MAX_EDGE_ROWS_PER_SIDE = 500  # if either human/gpt edge CSV has > this many rows, skip the pair

# =====================
# HELPERS
# =====================

def find_csv(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def sanitize_filename_part(s: str) -> str:
    s = (s or "").strip().replace("\n", " ")
    s = " ".join(s.split())
    s = s[:PROMPT_SNIPPET_LEN]
    safe = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_"):
            safe.append(ch)
        elif ch == " ":
            safe.append("_")
        else:
            safe.append("-")
    return "".join(safe) if safe else "prompt"


def figure_has_artists(fig: plt.Figure) -> bool:
    """Detect whether anything was actually drawn on the current figure."""
    if fig is None or not fig.axes:
        return False
    for ax in fig.axes:
        if ax.lines or ax.collections or ax.patches or ax.images or ax.texts:
            return True
    return False


def edgefile_candidates(pair_idx: int, side: str) -> List[Path]:
    """Return a list of candidate edge-CSV paths for given pair index and side ('human' or 'gpt')."""
    cands: List[Path] = []
    if side == "human":
        cands.append(EDGES_DIR_HUMAN / f"human_pair_{pair_idx}_edges.csv")
        cands.append(Path(f"human_pair_{pair_idx}_edges.csv"))
    else:  # gpt
        cands.append(EDGES_DIR_GPT / f"gpt_pair_{pair_idx}_edges.csv")
        cands.append(EDGES_DIR_GPT / f"gpt-3.5_pair_{pair_idx}_edges.csv")
        cands.append(Path(f"gpt_pair_{pair_idx}_edges.csv"))
        cands.append(Path(f"gpt-3.5_pair_{pair_idx}_edges.csv"))
    return cands


def pick_existing_path(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def count_edge_rows_quick(path: Path) -> int:
    """Fast line count minus header if present."""
    if not path or not path.exists():
        return -1
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
        rest = sum(1 for _ in f)
    header = 1 if ("," in first and ("source" in first.lower() or "target" in first.lower())) else 0
    total = (0 if first == "" else 1) + rest - header
    return max(0, total)


def graph_from_edgecsv(path: Path) -> nx.Graph:
    """Load an undirected weighted graph from a generic edge CSV with columns
    like [source,target,weight] (weight optional). If headerless, uses first two columns.
    """
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        return nx.Graph()
    cols = list(df.columns)
    u_col, v_col = cols[0], cols[1]
    w_col = cols[2] if len(cols) >= 3 and str(cols[2]).lower() == "weight" else None
    G = nx.Graph()
    for _, row in df.iterrows():
        u = row[u_col]
        v = row[v_col]
        w = float(row[w_col]) if w_col is not None and pd.notna(row[w_col]) else 1.0
        if G.has_edge(u, v):
            G[u][v]["weight"] = G[u][v].get("weight", 1.0) + w
        else:
            G.add_edge(u, v, weight=w)
    return G


def draw_with_networkx(G: nx.Graph, out_path: Path, title: Optional[str] = None):
    """Fallback renderer using NetworkX directly.
    Subsamples edges if very dense, sizes nodes by degree, writes a visible PNG.
    """
    # Subsample edges if graph is very dense
    if G.number_of_edges() > MAX_EDGES_DRAW:
        edges_with_w = [(u, v, d.get("weight", 1.0)) for u, v, d in G.edges(data=True)]
        edges_with_w.sort(key=lambda x: x[2], reverse=True)
        keep = set((u, v) for u, v, _ in edges_with_w[:MAX_EDGES_DRAW])
        H = nx.Graph()
        H.add_nodes_from(G.nodes(data=True))
        for u, v in keep:
            H.add_edge(u, v, **G[u][v])
        Gdraw = H
    else:
        Gdraw = G

    fig, ax = plt.subplots(figsize=(10, 8))
    if Gdraw.number_of_nodes() == 0 or Gdraw.number_of_edges() == 0:
        ax.text(0.5, 0.5, "(empty network)", ha="center", va="center")
        ax.set_axis_off()
        if title:
            ax.set_title(title)
        fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return

    pos = nx.spring_layout(Gdraw, seed=42, weight="weight")
    # Edge widths by weight (capped for readability)
    w = [Gdraw[u][v].get("weight", 1.0) for u, v in Gdraw.edges()]
    w_norm = [0.5 + 1.0 * min(4.0, wi) for wi in w]
    nx.draw_networkx_edges(Gdraw, pos, ax=ax, alpha=0.3, width=w_norm)

    # Node sizes by degree (log-scaled)
    deg = dict(Gdraw.degree())
    ns = [80.0 + 60.0 * np.log1p(deg[n]) for n in Gdraw.nodes()]
    nx.draw_networkx_nodes(Gdraw, pos, ax=ax, node_size=ns)

    # Labels for top-degree nodes
    top = sorted(deg.items(), key=lambda x: x[1], reverse=True)[: max(5, len(deg)//100)]
    labels = {n: n for n, _ in top}
    if labels:
        nx.draw_networkx_labels(Gdraw, pos, labels=labels, ax=ax, font_size=8)

    ax.set_axis_off()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

# =====================
# MAIN
# =====================

def main():
    csv_path = CSV_PATH
    if not csv_path:
        print("ERROR: Could not find 1000_stories.csv. Checked:")

    df = pd.read_csv(csv_path)
    required = {"prompt", "human", "gpt-3.5"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: CSV is missing required columns: {missing}")
        print("Found columns:", list(df.columns))
        sys.exit(1)

    emo = EmoScores(language=EMO_LANGUAGE)

    total_pairs = len(df)
    scan_n = total_pairs if SCAN_LIMIT is None else min(SCAN_LIMIT, total_pairs)
    print(
        f"Scanning up to {scan_n} pairs from: {csv_path} to collect {TARGET_PAIRS} "
        f"qualifying pairs (<= {MAX_EDGE_ROWS_PER_SIDE} edge rows per side)."
    )

    ok = 0
    for i in range(1, scan_n + 1):  # dataset is 1-indexed in filenames
        if ok >= TARGET_PAIRS:
            break

        row = df.iloc[i - 1]
        prompt = str(row.get("prompt", ""))
        text_h = str(row.get("human", ""))
        text_g = str(row.get("gpt-3.5", ""))

        # Edge CSV gating
        human_edge_path = pick_existing_path(edgefile_candidates(i, "human"))
        gpt_edge_path = pick_existing_path(edgefile_candidates(i, "gpt"))
        if human_edge_path is None or gpt_edge_path is None:
            print(
                f"Pair {i:02d}: edge CSV missing (human={human_edge_path is not None}, "
                f"gpt={gpt_edge_path is not None}); skipping."
            )
            continue
        human_rows = count_edge_rows_quick(human_edge_path)
        gpt_rows = count_edge_rows_quick(gpt_edge_path)
        print(f"Pair {i:02d}: edge rows — human={human_rows}, gpt={gpt_rows}")
        if human_rows > MAX_EDGE_ROWS_PER_SIDE or gpt_rows > MAX_EDGE_ROWS_PER_SIDE:
            print(f"Pair {i:02d}: exceeds row cap ({MAX_EDGE_ROWS_PER_SIDE}); skipping pair.")
            continue

        prompt_part = sanitize_filename_part(prompt)
        out_h = OUT_DIR / f"pair{i:02d}_{prompt_part}_human.png"
        out_g = OUT_DIR / f"pair{i:02d}_{prompt_part}_gpt-3.5.png"

        # --- Human ---
        drew_h = False
        if text_h.strip():
            try:
                plt.close('all')
                plt.figure(figsize=(10, 10))
                emo.draw_formamentis(fmn=emo.formamentis_network(text_h), **DRAW_KW)
                fig = plt.gcf()
                if not figure_has_artists(fig):
                    raise RuntimeError("No artists drawn; switching to fallback")
                fig.savefig(out_h, dpi=300, facecolor="white", bbox_inches="tight")
                plt.close(fig)
                drew_h = True
                print(f"Saved: {out_h}")
            except Exception as e:
                print(f"Human draw fallback (pair {i:02d}): {e}")
                try:
                    G_h = graph_from_edgecsv(human_edge_path)
                    draw_with_networkx(G_h, out_h, title="Formamentis (human)")
                    drew_h = True
                    print(f"Saved (fallback): {out_h}")
                except Exception as e2:
                    print(f"Failed HUMAN fallback pair {i:02d}: {e2}")
        else:
            print(f"Skipping HUMAN pair {i:02d}: empty text")

        # --- GPT ---
        drew_g = False
        if text_g.strip():
            try:
                plt.close('all')
                plt.figure(figsize=(10, 10))
                emo.draw_formamentis(fmn=emo.formamentis_network(text_g), **DRAW_KW)
                fig = plt.gcf()
                if not figure_has_artists(fig):
                    raise RuntimeError("No artists drawn; switching to fallback")
                fig.savefig(out_g, dpi=300, facecolor="white", bbox_inches="tight")
                plt.close(fig)
                drew_g = True
                print(f"Saved: {out_g}")
            except Exception as e:
                print(f"GPT draw fallback (pair {i:02d}): {e}")
                try:
                    G_g = graph_from_edgecsv(gpt_edge_path)
                    draw_with_networkx(G_g, out_g, title="Formamentis (gpt-3.5)")
                    drew_g = True
                    print(f"Saved (fallback): {out_g}")
                except Exception as e2:
                    print(f"Failed GPT fallback pair {i:02d}: {e2}")
        else:
            print(f"Skipping GPT pair {i:02d}: empty text")

        if drew_h and drew_g:
            ok += 1
            if ok >= TARGET_PAIRS:
                print(f"Reached target of {TARGET_PAIRS} qualifying pairs. Stopping scan.")
                break

    print(f"Finished. Collected {ok} qualifying pairs (target={TARGET_PAIRS}).")
    print(f"Images saved in: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()