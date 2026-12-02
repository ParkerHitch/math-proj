import csv
import re
import unicodedata
import numpy as np
import matplotlib.pyplot as plt

TEXT_COLS = {"Rk", "Player", "Team", "Pos", "Awards", "Player-additional"}
NO_PER_MIN = {
    "Age", "G", "GS", "MP", "FG%", "3P%", "2P%", "eFG%", "FT%",
    # wingspan dataset: heights/rates, not per-minute counting stats
    "height_wo_shoes_in", "wingspan_in", "height_wingspan_diff_in", "d_dpm",
}

WINGSPAN_PATH = "data/wingspan_all_2026-12-02.csv"
WINGSPAN_TEXT = {"nba_id", "player", "pos2", "primary_pos", "active", "team"}
# stats name -> wingspan name, for nicknames edit distance can't catch
ALIASES = {
    "Bub Carrington": "Carlton Carrington",
    "Nic Claxton": "Nicolas Claxton",
    "Bones Hyland": "Nah'Shon Hyland",
    "Ja Morant": "Temetrius Morant",
    "Ron Holland": "Ronald Holland II",
    "Yanic Konan Niederhäuser": "Yanic Konan Niederahuser",
}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}

def load(path="data/stats.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # traded players have a total row (2TM etc.) then per-team rows; keep the first
    seen = set()
    rows = [r for r in rows if not (r["Player-additional"] in seen or seen.add(r["Player-additional"]))]
    cols = [c for c in rows[0] if c not in TEXT_COLS]
    X = np.array([[float(r[c]) if r[c] else np.nan for c in cols] for r in rows])
    names = np.array([r["Player"] for r in rows])
    return cols, X, names

def normalize_name(s):
    """ASCII-fold + lowercase so 'Luka Doncic' and 'Luka Dončić' compare equal."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[.,']", "", s.lower()).replace("-", " ")  # C.J. -> cj
    return " ".join(w for w in s.split() if w not in SUFFIXES)

def levenshtein(a, b, cutoff=None):
    """Edit distance between a and b; abort early once the cutoff is exceeded."""
    if a == b:
        return 0
    if cutoff is not None and abs(len(a) - len(b)) > cutoff:
        return cutoff + 1
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        row_min = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            row_min = min(row_min, cur[j])
        if cutoff is not None and row_min > cutoff:
            return cutoff + 1
        prev = cur
    return prev[-1]

def closest_names(names, candidates, max_dist=None):
    """For each name, index of the candidate at lowest edit distance.

    Distances are computed on ASCII-folded, lowercased strings. With
    max_dist set, names whose best match is farther get index -1.
    """
    norm = [normalize_name(c) for c in candidates]
    lens = [len(c) for c in norm]
    exact = {}
    for i, c in enumerate(norm):
        exact.setdefault(c, i)

    idx, dists = [], []
    for name in names:
        key = normalize_name(name)
        if key in exact:  # fast path for exact (folded) matches
            idx.append(exact[key]); dists.append(0); continue
        # candidates ordered by length gap, so once the gap reaches the best
        # distance found so far no later candidate can improve on it
        order = sorted(range(len(norm)), key=lambda k: abs(lens[k] - len(key)))
        best, bi = float("inf"), -1
        for k in order:
            if abs(lens[k] - len(key)) >= best:
                break
            d = levenshtein(key, norm[k], cutoff=best)
            if d < best:
                best, bi = d, k
                if best == 0:
                    break
        if max_dist is not None and best > max_dist:
            best, bi = float("inf"), -1
        idx.append(bi); dists.append(best)
    return idx, dists

def load_wingspan(path=WINGSPAN_PATH):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["active"] != "true")  # duplicate names: active player wins
    cols = [c for c in rows[0] if c not in WINGSPAN_TEXT]
    W = np.array([[float(r[c]) if r[c] else np.nan for c in cols] for r in rows])
    names = [r["player"] for r in rows]
    return cols, W, names

def join_stats_wingspan(cols, X, names, max_dist=None):
    """Attach wingspan rows to stats rows, matching names by lowest edit distance."""
    wcols, W, wnames = load_wingspan()
    idx, dists = closest_names([ALIASES.get(n, n) for n in names], wnames, max_dist=max_dist)
    Wj = np.full((len(names), W.shape[1]), np.nan)
    for i, k in enumerate(idx):
        if k != -1:
            Wj[i] = W[k]
    matches = [(n, wnames[k] if k != -1 else None, d) for n, k, d in zip(names, idx, dists)]
    return cols + wcols, np.hstack([X, Wj]), names, matches

def plot_pair(cols, X, a, b):
    D = X[:, [cols.index(a), cols.index(b)]]
    C = np.cov(D, rowvar=False)
    vals, vecs = np.linalg.eigh(C)
    mu = D.mean(axis=0)

    plt.scatter(D[:, 0], D[:, 1], s=8, alpha=0.5)
    for v, w in zip(vals, vecs.T):
        end = mu + 2 * np.sqrt(v) * w  # 2 std devs along eigenvector
        plt.plot([mu[0], end[0]], [mu[1], end[1]], "r-", lw=2)
    plt.xlabel(a); plt.ylabel(b); plt.axis("equal")
    plt.title(f"{a} vs {b}  eigvals={np.round(vals, 1)}")
    plt.show()
    return C, vals, vecs

def list_evecs(cols, C):
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(-np.abs(vals))  # largest magnitude first
    vals, vecs = vals[order], vecs[:, order]

    print(f"{'#':>3} {'eigval':>12} " + " ".join(f"{c:>7}" for c in cols))
    for i, (v, w) in enumerate(zip(vals, vecs.T)):
        print(f"{i:>3} {v:>12.4g} " + " ".join(f"{x:>7.3f}" for x in w))
    return vals, vecs

def per_minute(cols, X):
    """Divide counting stats by MP; drop MP (would be all 1s)."""
    mp = X[:, cols.index("MP")]
    keep = [i for i, c in enumerate(cols) if c != "MP"]
    P = X.copy()
    for i, c in enumerate(cols):
        if c not in NO_PER_MIN:
            P[:, i] /= mp
    return [cols[i] for i in keep], P[:, keep]

REDUNDANT = {"FG", "FGA", "TRB", "PTS", "eFG%", "wingspan_in", "height_wingspan_diff_in", "d_dpm"}  # sums/derivations of other cols

def drop(cols, X, names):
    keep = [i for i, c in enumerate(cols) if c not in names]
    return [cols[i] for i in keep], X[:, keep]

def corr_evecs(cols, X):
    Z = (X - X.mean(0)) / X.std(0)  # standardize -> cov(Z) is correlation matrix
    return list_evecs(cols, np.cov(Z, rowvar=False))

def plot_proj(cols, X, i, j, xlabel, ylabel, names=None):
    """Project standardized data onto correlation evecs i and j."""
    Z = (X - X.mean(0)) / X.std(0)
    vals, vecs = np.linalg.eigh(np.cov(Z, rowvar=False))
    order = np.argsort(-np.abs(vals))
    vals, vecs = vals[order], vecs[:, order]
    P = Z @ vecs[:, [i, j]]  # coordinates along the two evecs
    pct = 100 * vals / vals.sum()

    fig, ax = plt.subplots()
    ax.scatter(P[:, 0], P[:, 1], s=8, alpha=0.5, picker=5)
    if names is not None:  # click a point -> show name
        def on_pick(e):
            k = e.ind[0]
            ax.annotate(names[k], P[k], fontsize=8)
            fig.canvas.draw_idle()
        fig.canvas.mpl_connect("pick_event", on_pick)
    plt.axhline(0, c="gray", lw=0.5); plt.axvline(0, c="gray", lw=0.5)
    plt.xlabel(f"evec {i}: {xlabel}  (λ={vals[i]:.2f}, {pct[i]:.0f}% var)")
    plt.ylabel(f"evec {j}: {ylabel}  (λ={vals[j]:.2f}, {pct[j]:.0f}% var)")
    plt.axis("equal")
    plt.tight_layout()
    plt.show()
    return P

if __name__ == "__main__":
    cols, X, names = load()
    print(X.shape)
    print(cols)

    print("\n== Join wingspan by lowest name distance ==")
    cols, X, names, matches = join_stats_wingspan(cols, X, names, max_dist=1)
    n_exact = sum(d == 0 for _, _, d in matches)
    print(f"joined {X.shape[0]} rows x {X.shape[1]} cols; exact folded-name matches: {n_exact}/{len(matches)}")
    print("worst matches (name -> wingspan):")
    for s, w, d in sorted(matches, key=lambda m: -m[2])[:10]:
        print(f"  d={d:>2}  {s!r} -> {w!r}")

    has_h = ~np.isnan(X[:, cols.index("height_wo_shoes_in")])
    print(f"dropping {(~has_h).sum()} players with no height match")
    X, names = X[has_h], names[has_h]

    X = np.nan_to_num(X)  # NaN (0 attempts) -> 0
    C = np.cov(X, rowvar=False)
    print(C.shape)

    print("\n== Correlation evecs (raw totals) ==")
    corr_evecs(cols, X)

    MIN_MP = 200
    mask = X[:, cols.index("MP")] >= MIN_MP
    Xf, names_f = X[mask], names[mask]
    print(f"\n== Correlation evecs (per minute, MP >= {MIN_MP}, n={len(Xf)}) ==")
    corr_evecs(*per_minute(cols, Xf))

    print(f"\n== Same, redundant cols dropped: {sorted(REDUNDANT)} ==")
    cols_r, Xr = drop(*per_minute(cols, Xf), REDUNDANT)

    print(f"Calculating cov of Xr with shape: {Xr.shape}")

    corr_evecs(cols_r, Xr)
    plot_proj(cols_r, Xr, 0, 1,
              "small shooter (-) <-> big man (+)",
              "role player (-) <-> star scorer (+)", names_f)
    print(plot_pair(cols, X, "ORB", "DRB"))
