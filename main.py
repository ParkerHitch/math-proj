import csv
import numpy as np
import matplotlib.pyplot as plt

TEXT_COLS = {"Rk", "Player", "Team", "Pos", "Awards", "Player-additional"}
NO_PER_MIN = {"Age", "G", "GS", "MP", "FG%", "3P%", "2P%", "eFG%", "FT%"}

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

REDUNDANT = {"FG", "FGA", "TRB", "PTS", "eFG%"}  # sums/derivations of other cols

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
    plt.show()
    return P

if __name__ == "__main__":
    cols, X, names = load()
    print(X.shape)
    print(cols)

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
    corr_evecs(cols_r, Xr)
    plot_proj(cols_r, Xr, 0, 1,
              "perimeter (-) <-> interior (+)",
              "off-ball (-) <-> ball-handler (+)", names_f)
    print(plot_pair(cols, X, "ORB", "DRB"))
