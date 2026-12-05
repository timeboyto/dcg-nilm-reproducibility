# -*- coding: utf-8 -*-
"""V15: 第二真实聚合 AMPds2 外部验证（回应 R1.3 / P1-1 / P1-3）

AMPds2 是不同于 UK-DALE 的真实住宅：mains=MHE+WHE 为上游实测总表，
whe/hpe/cde 为其子回路，残差包含其他负载（非设备求和的构造 aggregate）。
协议与 V9 同构：15 seeds、源/目标时间切分、20% 校准、85/15 源划分、
pi_s 门控 (π*=0.1, π_sparse=0.01, Q*=0.99)、P1/P2/Otsu/oracle。
时间分辨率 15 min（与 UK-DALE 6 s 不同），ON 阈值 theta=500 W（数据集说明）。
"""
import os, json, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.mixture import GaussianMixture
from scipy import stats

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
AMP = os.path.join(ROOT, "data", "ampds2", "ampds2_15min.parquet")
OUT = os.path.join(HERE, "..", "results")
W, DS = 33, 1
L = W
SEEDS = list(range(15))
PI_STAR, Q_STAR, PI_SPARSE, THETA = 0.1, 0.99, 0.01, 500.0
APPS = [("whe", "water heater"), ("hpe", "heat pump"), ("cde", "clothes dryer")]


class Net(nn.Module):
    def __init__(self, alpha):
        super().__init__(); self.alpha = float(alpha)
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 1, 3, padding=1))
    def forward(self, x):
        c = x - x.mean(1, keepdim=True); sd = x.std(1, keepdim=True, unbiased=False) + 1e-5
        z = c / (sd ** self.alpha)
        return self.net(z.unsqueeze(1)).squeeze(1)[:, L // 2]


def train(m, X, y, Xv, yv, seed, epochs=18):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    xt, yt = torch.tensor(X), torch.tensor(y); xv, yvt = torch.tensor(Xv), torch.tensor(yv)
    best, bst, wait = float("inf"), None, 0; bs = 256; n = len(xt)
    for ep in range(epochs):
        m.train(); perm = np.random.RandomState(seed + ep).permutation(n)
        for i in range(0, n, bs):
            j = perm[i:i + bs]; opt.zero_grad()
            ((m(xt[j]) - yt[j]) ** 2).mean().backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = float(((m(xv) - yvt) ** 2).mean())
        if vl < best - 1e-6: best, wait, bst = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 5: break
    m.load_state_dict(bst); return m


def predict(m, X):
    m.eval()
    with torch.no_grad(): return m(torch.tensor(X)).numpy()


def mw(a, idx):
    return np.stack([a[i - W // 2:i - W // 2 + W:DS] for i in idx]).astype(np.float32)


def gmm_pi(s):
    try:
        gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(s.reshape(-1, 1))
        return float(gm.weights_[np.argsort(gm.means_.ravel())][1])
    except Exception: return 0.1


def tau_gmm(s, pi): return float(np.percentile(s, (1 - min(gmm_pi(s), pi)) * 100))


def otsu(s):
    h, e = np.histogram(s, bins=256); h = h.astype(float); h /= h.sum()
    om = np.cumsum(h); mu = np.cumsum(h * e[:-1]); mt = mu[-1]
    den = om * (1 - om)
    vb = np.where(den > 0, (mt * om - mu) ** 2 / np.where(den > 0, den, 1), 0)
    return float(e[int(np.argmax(vb))])


def f1(yb, pred):
    tp = int(((yb == 1) & (pred == 1)).sum()); fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def stats_all(d):
    d = np.asarray(d, float); n = len(d)
    _, tp = stats.ttest_1samp(d, 0.0)
    try: _, wp = stats.wilcoxon(d, alternative="two-sided")
    except Exception: wp = 1.0
    rng = np.random.RandomState(0); boot = np.array([d[rng.randint(0, n, n)].mean() for _ in range(2000)])
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    signs = np.array(list(itertools.product([-1, 1], repeat=n)), dtype=np.int8)
    pex = float((np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12).mean())
    return {"mean_diff": round(float(d.mean()), 4), "t_p": float(tp), "w_p": float(wp),
            "ci95": [round(ci[0], 4), round(ci[1], 4)], "p_exact": round(pex, 7),
            "n_pos": int((d > 0).sum()), "n": n,
            "sig_bonf": bool(tp < 0.05 / 3 and wp < 0.05 / 3 and ci[0] > 0)}


def main():
    d = pd.read_parquet(AMP).sort_values("ts").reset_index(drop=True)
    ts = d["ts"]
    split = pd.Timestamp("2014-01-01", tz="UTC")
    ns = int((ts < split).sum())
    agg = d["mains"].values.astype(float)
    idx_src = np.arange(W // 2, ns - W // 2 - 1, 4)
    sel = np.random.RandomState(0).choice(len(idx_src), min(5000, len(idx_src)), replace=False); sel.sort()
    idx_src = idx_src[sel]
    idx_tgt = np.arange(ns + W // 2, len(d) - W // 2 - 1, 4)
    nc = max(10, int(0.2 * len(idx_tgt)))
    idx_cal, idx_test = idx_tgt[:nc], idx_tgt[nc:]
    print(f"AMPds2 src={len(idx_src)} cal={len(idx_cal)} test={len(idx_test)} "
          f"range={ts.min()}..{ts.max()} split={split}", flush=True)
    rep = {"purpose": "V15 second real aggregate external validation (AMPds2)",
           "dataset": {"name": "AMPds2", "aggregate": "mains = MHE + WHE (upstream real meter)",
                       "resolution": "15 min", "theta_W": THETA,
                       "source": "2012-04-01..2013-12-31", "target": "2014-01-01..2014-04-01"},
           "protocol": {"W": W, "DS": DS, "src_step": 4, "tgt_step": 4, "src_windows": len(idx_src),
                        "cal_frac": 0.2, "src_val_frac": 0.15, "seeds": SEEDS,
                        "PI_STAR": PI_STAR, "Q_STAR": Q_STAR, "PI_SPARSE": PI_SPARSE},
           "apps": {}}
    Xs = mw(agg, idx_src); Xca = mw(agg, idx_cal); Xte = mw(agg, idx_test)
    for col, name in APPS:
        y = d[col].values.astype(float)
        ys = y[idx_src]; nv = int(0.15 * len(ys))
        Xtr, Xv, ytr, yv = Xs[:-nv], Xs[-nv:], ys[:-nv], ys[-nv:]
        yb = (y[idx_test] > THETA).astype(int)
        pi = float((ytr > THETA).mean()); alpha = 1.0 if pi >= PI_STAR else 0.0
        rec = {"name": name, "pi_s": round(pi, 4), "alpha": alpha, "test_pos": int(yb.sum()),
               "P1": [], "P2": [], "Otsu": [], "P4": [],
               "fa_alpha0": [], "fa_alpha1": []}
        for seed in SEEDS:
            m0 = train(Net(0.0), Xtr, ytr, Xv, yv, seed)
            s0c, s0t = predict(m0, Xca), predict(m0, Xte)
            t1 = tau_gmm(s0c, pi)
            rec["P1"].append(round(f1(yb, (s0t > t1).astype(int)), 4))
            rec["fa_alpha0"].append(round(f1(yb, (s0t > t1).astype(int)), 4))
            m1 = train(Net(1.0), Xtr, ytr, Xv, yv, seed)
            s1c, s1t = predict(m1, Xca), predict(m1, Xte)
            # 固定 alpha=1 表示下的 GMM 阈值（纯表示效应）
            rec["fa_alpha1"].append(round(f1(yb, (s1t > tau_gmm(s1c, pi)).astype(int)), 4))
            st, sc = (s1t, s1c) if alpha == 1 else (s0t, s0c)
            rec["Otsu"].append(round(f1(yb, (st > otsu(sc)).astype(int)), 4))
            t2 = float(np.percentile(st, Q_STAR * 100)) if pi < PI_SPARSE else tau_gmm(sc, pi)
            rec["P2"].append(round(f1(yb, (st > t2).astype(int)), 4))
            qs = np.unique(np.percentile(st, np.linspace(0, 100, 101)))
            rec["P4"].append(round(max(f1(yb, (st > t).astype(int)) for t in qs), 4))
        p1 = np.array(rec["P1"]); p2 = np.array(rec["P2"])
        rec["mean"] = {k: round(float(np.mean(rec[k])), 4) for k in ["P1", "P2", "Otsu", "P4", "fa_alpha0", "fa_alpha1"]}
        rec["std"] = {k: round(float(np.std(rec[k], ddof=1)), 4) for k in ["P1", "P2"]}
        rec["stats_P2_P1"] = stats_all(p2 - p1)
        rec["stats_alpha1_alpha0"] = stats_all(np.array(rec["fa_alpha1"]) - np.array(rec["fa_alpha0"]))
        rep["apps"][col] = rec
        print(f"[{col}] pi={pi:.4f} alpha={alpha} P1={rec['mean']['P1']}±{rec['std']['P1']} "
              f"P2={rec['mean']['P2']}±{rec['std']['P2']} Otsu={rec['mean']['Otsu']} "
              f"fa0={rec['mean']['fa_alpha0']} fa1={rec['mean']['fa_alpha1']} "
              f"d={rec['stats_P2_P1']['mean_diff']} CI={rec['stats_P2_P1']['ci95']} p={rec['stats_P2_P1']['p_exact']}",
              flush=True)
    p = os.path.join(OUT, "v15_ampds2_external.json")
    json.dump(rep, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", p)


if __name__ == "__main__":
    main()
