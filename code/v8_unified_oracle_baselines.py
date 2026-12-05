# -*- coding: utf-8 -*-
"""
补强 V8: 统一数据口径 + 补基线（回应 R1/R2/R3 评审）
====================================================================
解决四类审稿硬伤:
  1. 15-seed 同表征 oracle (修正 nstep P4 口径错误: fridge 0.582 -> 正确值)
     —— 用保存的 15-seed 预测, 101分位扫 test 标签, 上界不参与选择
  2. Otsu/GHOST 阈值基线 (纯无标签, 单分布)
  3. RevIN 基线 (可学习仿射实例归一化 + denorm, 与 alpha=1 最直接的对照)
  4. 统一 microwave F1 口径: 全文以本脚本 15-seed 统一复算为准
复用 v1_predictions.npz 的 15-seed 预测保证与主结果/消融同口径; RevIN 需重训。
结果: 实验1/results/v8_unified_oracle_baselines.json/.log
"""
import os, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.mixture import GaussianMixture

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
RES = os.path.join(HERE, "..", "results")
DATA = os.path.join(ROOT, "data")
W, DS = 599, 3; L = len(range(0, W, DS))
SRC_END = pd.Timestamp("2017-03-01"); TGT_START = pd.Timestamp("2017-03-12")
SEEDS = list(range(15))
PI_STAR = 0.1; Q_STAR = 0.99; PI_SPARSE = 0.01
z = np.load(os.path.join(RES, "v1_predictions.npz"))
APPS = {"fridge": "fridge", "washer": "washing_machine", "microwave": "microwave"}


def gmm_pi(s):
    try:
        gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(s.reshape(-1, 1))
        return float(gm.weights_[np.argsort(gm.means_.ravel())][1])
    except Exception:
        return 0.1

def tau_gmm(s, pi_s):
    return float(np.percentile(s, (1 - min(gmm_pi(s), pi_s)) * 100))

def f1(yb, pred):
    tp = int(((yb==1)&(pred==1)).sum()); fp = int(((yb==0)&(pred==1)).sum())
    fn = int(((yb==1)&(pred==0)).sum())
    return 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0.0

def otsu_threshold(s):
    """Otsu on 256-bin histogram of score distribution (unlabeled)."""
    hist, edges = np.histogram(s, bins=256)
    hist = hist.astype(float); hist /= hist.sum()
    omega = np.cumsum(hist); mu = np.cumsum(hist * edges[:-1])
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    var_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / np.where(denom > 0, denom, 1), 0)
    t = int(np.argmax(var_b))
    return float(edges[t])

class RevINNet(nn.Module):
    """标准 RevIN: 实例归一化 + 可学习仿射 -> 网络 -> denorm 回原量纲"""
    def __init__(self):
        super().__init__()
        self.affine_a = nn.Parameter(torch.ones(1)); self.affine_b = nn.Parameter(torch.zeros(1))
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 1, 3, padding=1))
    def forward(self, x):
        mean = x.mean(1, keepdim=True); std = x.std(1, keepdim=True, unbiased=False) + 1e-5
        xn = (x - mean) / std * self.affine_a + self.affine_b
        out = self.net(xn.unsqueeze(1)).squeeze(1)[:, L // 2]
        return out * std[:, 0] + mean[:, 0]  # denorm

def train(m, X, y, Xv, yv, seed, epochs=18):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    xt, yt = torch.tensor(X), torch.tensor(y); xv, yvt = torch.tensor(Xv), torch.tensor(yv)
    best, bst, wait = float("inf"), None, 0; bs = 256; n = len(xt)
    for ep in range(epochs):
        m.train(); perm = np.random.RandomState(seed + ep).permutation(n)
        for i in range(0, n, bs):
            j = perm[i:i+bs]; opt.zero_grad(); ((m(xt[j])-yt[j])**2).mean().backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = float(((m(xv)-yvt)**2).mean())
        if vl < best - 1e-6: best, wait, bst = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 5: break
    m.load_state_dict(bst); return m

def main():
    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = W//2; hi = n-pp-1
    ns = int((pd.Series(dt)<SRC_END).sum()); ng = int(((pd.Series(dt)>=SRC_END)&(pd.Series(dt)<TGT_START)).sum())
    idx_src = np.arange(pp, min(hi, ns-pp-1), 10)
    sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort(); idx_src = idx_src[sel]
    idx_tgt = np.arange(ns+ng+pp, hi, 60); nc = max(10, int(0.2*len(idx_tgt)))
    idx_cal, idx_test = idx_tgt[:nc], idx_tgt[nc:]
    agg = ud["aggregate"].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
    def mw(idx): return np.stack([agg[i-pp:i-pp+W:DS] for i in idx]).astype(np.float32)
    Xs = mw(idx_src); Xcal = mw(idx_cal); Xte = mw(idx_test)

    report = {"purpose": "V8 unified oracle + Otsu/GHOST + RevIN baselines (review response)",
              "protocol": {"seeds": SEEDS, "oracle": "101 quantiles of test predictions with test labels; upper bound only",
                           "note": "oracle uses same representation as P2 (alpha selected by rule)"},
              "apps": {}}
    for app, col in APPS.items():
        ys = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)[idx_src]
        nv = int(0.15*len(ys)); Xtr, ytr, Xv, yv = Xs[:-nv], ys[:-nv], Xs[-nv:], ys[-nv:]
        pi_s = float((ytr>10).mean()); alpha = 1.0 if pi_s>=PI_STAR else 0.0
        yte = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)[idx_test]
        yb = (yte>10).astype(int)
        s0 = z[f"{app}__s0_te"]; s1 = z[f"{app}__s1_te"]; s0c = z[f"{app}__s0_ca"]; s1c = z[f"{app}__s1_ca"]
        st_rule = s1 if alpha==1.0 else s0; sc_rule = s1c if alpha==1.0 else s0c
        oracles, otsu_f1, p1_f1, p2_f1 = [], [], [], []
        for i in range(15):
            # 同表征 oracle (101 分位, test 标签)
            qs = np.unique(np.percentile(st_rule[i], np.linspace(0, 100, 101)))
            oracles.append(round(max(f1(yb, (st_rule[i]>t).astype(int)) for t in qs), 4))
            # Otsu (纯无标签, 用 calibration 分布定阈值, 应用到 test)
            tt = otsu_threshold(sc_rule[i])
            otsu_f1.append(round(f1(yb, (st_rule[i]>tt).astype(int)), 4))
            # 统一 P1/P2
            tau1 = tau_gmm(s0c[i], pi_s)
            p1_f1.append(round(f1(yb, (s0[i]>tau1).astype(int)), 4))
            tau2 = float(np.percentile(st_rule[i], Q_STAR*100)) if pi_s<PI_SPARSE else tau_gmm(sc_rule[i], pi_s)
            p2_f1.append(round(f1(yb, (st_rule[i]>tau2).astype(int)), 4))
        # RevIN (需重训, 15 seed)
        rev_f1 = []
        for seed in SEEDS:
            m = train(RevINNet(), Xtr, ytr, Xv, yv, seed)
            m.eval()
            with torch.no_grad(): sr = m(torch.tensor(Xte)).numpy()
            pi1 = gmm_pi(np.percentile(sr, np.linspace(0,100,200)))
            tr = float(np.percentile(sr, (1-min(pi1, pi_s))*100))
            if pi_s < PI_SPARSE: tr = float(np.percentile(sr, Q_STAR*100))
            rev_f1.append(round(f1(yb, (sr>tr).astype(int)), 4))
        report["apps"][app] = {
            "pi_s": round(pi_s, 4), "alpha": alpha, "test_pos": int(yb.sum()),
            "oracle_mean": round(float(np.mean(oracles)), 4), "oracle_std": round(float(np.std(oracles, ddof=1)), 4),
            "oracle_all": oracles, "otsu_mean": round(float(np.mean(otsu_f1)), 4),
            "revin_mean": round(float(np.mean(rev_f1)), 4), "revin_std": round(float(np.std(rev_f1, ddof=1)), 4),
            "p1_mean": round(float(np.mean(p1_f1)), 4), "p2_mean": round(float(np.mean(p2_f1)), 4),
        }
        a = report["apps"][app]
        print(f"[{app}] pi_s={pi_s:.4f} test_pos={yb.sum()} oracle={a['oracle_mean']:.4f}±{a['oracle_std']:.4f} "
              f"Otsu={a['otsu_mean']:.4f} RevIN={a['revin_mean']:.4f}±{a['revin_std']:.4f} "
              f"P1={a['p1_mean']:.4f} P2={a['p2_mean']:.4f}", flush=True)
    with open(os.path.join(RES, "v8_unified_oracle_baselines.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nwritten v8_unified_oracle_baselines.json", flush=True)

if __name__ == "__main__":
    main()
