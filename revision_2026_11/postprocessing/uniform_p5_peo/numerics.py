"""Source-preserved numerical functions from previously validated analysis scripts."""

import numpy as np

from numba import njit

from scipy.fft import rfft,irfft,next_fast_len

KB=1.380649e-23

E_CHG=1.602176634e-19

def fit(t_ns, msd, start, end):
    if not np.isfinite([start, end]).all() or end <= start:
        return {"status": "no_window", "D_cm2s": np.nan}
    mask = (t_ns >= start) & (t_ns <= end)
    x, y = t_ns[mask], msd[mask]
    if len(x) < 3:
        return {"status": "insufficient_points", "D_cm2s": np.nan}
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    total = np.sum((y - y.mean()) ** 2)
    positive = (x > 0) & (y > 0)
    beta = np.polyfit(np.log(x[positive]), np.log(y[positive]), 1)[0] if positive.sum() >= 3 else np.nan
    return {"status": "ok" if slope > 0 else "nonpositive_slope", "D_cm2s": slope / 6 * 1e-5,
            "start_ns": float(x[0]), "end_ns": float(x[-1]), "fit_points": len(x),
            "slope_nm2_per_ns": slope, "intercept_nm2": intercept,
            "R2": 1 - np.sum(resid ** 2) / total if total > 0 else np.nan, "loglog_beta": beta}

def fft_msd(coords):
    """All-time-origin, equal-particle MSD, checked against direct summation."""
    n, particles, _ = coords.shape
    r = (coords - coords[0]).reshape(n, -1)
    nfft = next_fast_len(2 * n)
    ft = rfft(r, n=nfft, axis=0, workers=1)
    ac = irfft(ft * ft.conj(), n=nfft, axis=0, workers=1)[:n].sum(axis=1)
    sq = np.square(r).sum(axis=1)
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    k = np.arange(n)
    ans = (cs[n-k] + cs[n] - cs[k] - 2 * ac) / (n-k) / particles
    ans[0] = 0
    if np.min(ans) < -1e-8:
        raise ValueError("Negative FFT MSD outside numerical tolerance")
    return np.maximum(ans, 0)

@njit(cache=True)
def add_pop(pop,codes,n=100):
    par=np.arange(2*n);nl=np.zeros(2*n,np.int64);na=np.zeros(2*n,np.int64)
    for code in codes:
        x=code//n;y=n+code%n
        while par[x]!=x:x=par[x]
        while par[y]!=y:y=par[y]
        if x!=y:par[y]=x
    for v in range(2*n):
        x=v
        while par[x]!=x:x=par[x]
        if v<n:nl[x]+=1
        else:na[x]+=1
    largest=0
    for v in range(2*n):
        if nl[v]+na[v]>0:
            pop[nl[v],na[v]]+=1
            largest=max(largest,nl[v]+na[v])
    return largest

@njit(cache=True)
def mark_episodes(contacts):
    # Input/output is (pair, time), contiguous per molecular pair.
    n,t=contacts.shape;hist=np.zeros(t+1,np.int64);censored=0
    for j in range(n):
        start=-1
        for i in range(t+1):
            active=i<t and contacts[j,i]>0
            if active and start<0:start=i
            if not active and start>=0:
                dur=i-start-1 # elapsed ps, not number of samples
                hist[dur]+=1
                if start==0 or i==t:censored+=1
                bits=0
                if dur>=5:bits|=1
                if dur>=10:bits|=2
                if dur>=20:bits|=4
                for k in range(start,i):contacts[j,k]=bits
                start=-1
    return hist,censored

@njit(cache=True)
def persistence_pops(contacts):
    pops=np.zeros((3,101,101));n,t=contacts.shape
    buf=np.empty(n,np.int64)
    for f in range(t):
        for v in range(3):
            k=0
            for j in range(n):
                if contacts[j,f]&(1<<v):buf[k]=j;k+=1
            add_pop(pops[v],buf[:k])
    return pops/t

def smooth(y: np.ndarray, window: int = 7) -> np.ndarray:
    if y.size < window:
        return y.copy()
    kernel = np.ones(window, dtype=float) / float(window)
    pad = window // 2
    return np.convolve(np.pad(y, pad, mode="edge"), kernel, mode="valid")

def first_peak_minimum(r: np.ndarray, g: np.ndarray) -> dict[str, float]:
    out = {"peak_nm": np.nan, "peak_g": np.nan, "first_min_nm": np.nan, "first_min_g": np.nan}
    if r.size == 0 or g.size == 0:
        return out
    gs = smooth(np.asarray(g, dtype=float), 7)
    peak_mask = (r >= 0.12) & (r <= 0.30)
    if not np.any(peak_mask):
        return out
    peak_candidates = np.where(peak_mask)[0]
    peak_idx = int(peak_candidates[np.nanargmax(gs[peak_candidates])])
    out["peak_nm"] = float(r[peak_idx])
    out["peak_g"] = float(g[peak_idx])

    min_mask = (r > r[peak_idx] + 0.02) & (r <= 0.60)
    idxs = np.where(min_mask)[0]
    chosen = None
    for idx in idxs[1:-1]:
        if gs[idx] <= gs[idx - 1] and gs[idx] <= gs[idx + 1]:
            chosen = int(idx)
            break
    if chosen is None and idxs.size:
        chosen = int(idxs[np.nanargmin(gs[idxs])])
    if chosen is not None:
        out["first_min_nm"] = float(r[chosen])
        out["first_min_g"] = float(g[chosen])
    return out

def sigma_from_pop(
    pop: np.ndarray,
    d_li_cm2s: float,
    d_an_cm2s: float,
    volume_nm3: float,
    temperature_k: float,
    max_cluster: int,
) -> float:
    """cNE0 conductivity with formal cluster net charge z_ij = i - j.

    alpha_ij is the average number of clusters per frame, not a normalized
    fraction. Positively charged clusters use Li diffusivity; negatively charged
    clusters use anion diffusivity; neutral clusters contribute zero.
    """
    v_cm3 = volume_nm3 * 1e-21
    pref = (E_CHG**2) / (KB * temperature_k * v_cm3)
    sigma = 0.0
    imax = min(int(max_cluster), pop.shape[0])
    jmax = min(int(max_cluster), pop.shape[1])
    for i in range(imax):
        for j in range(jmax):
            nij = float(pop[i, j])
            if nij == 0.0 or i == j:
                continue
            q = i - j
            d_eff = d_li_cm2s if q > 0 else d_an_cm2s
            sigma += pref * (q * q) * nij * d_eff
    return float(sigma)

def add_pop_from_codes(pop: np.ndarray, codes: np.ndarray, n_li: int, n_an: int) -> int:
    """Add one frame's cluster counts from Li-anion contact codes.

    codes encode molecular contacts as li_index * n_an + anion_index.
    Returns the largest cluster size observed in this frame.
    """
    if codes.size == 0:
        pop[1, 0] += n_li
        pop[0, 1] += n_an
        return 1

    n_tot = n_li + n_an
    parent = np.arange(n_tot, dtype=np.int32)
    rank = np.zeros(n_tot, dtype=np.int8)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return int(x)

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    li = (codes // n_an).astype(np.int32, copy=False)
    an = (codes % n_an).astype(np.int32, copy=False)
    for li_i, an_i in zip(li, an):
        union(int(li_i), n_li + int(an_i))

    active_li = np.unique(li)
    active_an = np.unique(an)
    comp_li: dict[int, int] = {}
    comp_an: dict[int, int] = {}
    for li_i in active_li:
        root = find(int(li_i))
        comp_li[root] = comp_li.get(root, 0) + 1
    for an_i in active_an:
        root = find(n_li + int(an_i))
        comp_an[root] = comp_an.get(root, 0) + 1

    largest = 1
    for root in set(comp_li) | set(comp_an):
        i = comp_li.get(root, 0)
        j = comp_an.get(root, 0)
        largest = max(largest, i + j)
        if i < pop.shape[0] and j < pop.shape[1]:
            pop[i, j] += 1.0

    free_li = n_li - len(active_li)
    free_an = n_an - len(active_an)
    if free_li:
        pop[1, 0] += free_li
    if free_an:
        pop[0, 1] += free_an
    return int(largest)
