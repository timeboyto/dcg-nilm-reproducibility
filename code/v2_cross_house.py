# -*- coding: utf-8 -*-
"""
补强验证 V2: 跨家庭/跨数据集复现（回应"单一家庭/单一数据集结论不外推"质疑）
================================================================================
设定（与原稿跨域协议一致）:
  源域 = UK-DALE house1 前段(真实 aggregate, 有标签) -> 训练冻结回归器
  目标域 = REDD house2 / house3 的 train段(仅作无标签校准) / test段(评估)
  目标域零标签参与阈值估计; π_s 与 alpha/阈值规则全部来自源域, 事前锁定。

重要限制(必须如实写进裁决):
  REDD house2/3 的 aggregate_power = 设备通道线性之和(审计 V0: 残差=0, corr=1),
  属构造 aggregate。因此本验证只能证明"跨家庭、构造协议下的相对方法优势",
  不能作为真实数据泛化证据。

对照: P1 原稿 mlp+TQTC / P2 N方法 / P3 selftrain; 15 seed 配对; Bonferroni。
规则: alpha: pi_s>=0.1 -> alpha=1 else 0;
      阈值: pi_s<0.01 -> test q0.99; else cal GMM-min(TQTC);
      pi_s 一律取源域(UK-DALE)值, 不使用目标域标签。
结果: 实验1/results/v2_cross_house.json/.log
"""
import os, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score
from scipy import stats

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
DATA_U = os.path.join(ROOT, "data")
DATA_R = os.path.join(ROOT, "data", "redd")
OUT = os.path.join(HERE, "..", "results")
W, DS = 599, 3; L = len(range(0, W, DS))
SRC_END = pd.Timestamp("2017-03-01")
SEEDS = list(range(15))
ALPHA_BONF = 0.05 / 3
BOOT_N = 2000
PI_STAR = 0.1; Q_STAR = 0.99; PI_SPARSE = 0.01
# 源域设备 -> REDD列名映射
COMPS = [("fridge", "fridge", 0.391), ("microwave", "microwave", 0.002),
         ("washer", "washing machine", 0.039)]


class Net(nn.Module):
    def __init__(self, alpha):
        super().__init__(); self.alpha = float(alpha)
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 1, 3, padding=1))
    def forward(self, x):
        c = x - x.mean(1, keepdim=True)
        sd = x.std(1, keepdim=True, unbiased=False) + 1e-5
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
            j = perm[i:i + bs]; opt.zero_grad(); ((m(xt[j]) - yt[j]) ** 2).mean().backward(); opt.step()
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


def make_windows(agg, idx, max_n=None):
    idx = np.asarray(idx)
    if max_n is not None and len(idx) > max_n:
        sel = np.random.RandomState(0).choice(len(idx), max_n, replace=False); sel.sort(); idx = idx[sel]
    return np.stack([agg[i - W // 2: i - W // 2 + W: DS] for i in idx]).astype(np.float32)


def f1(yb, pred):
    tp = int(((yb == 1) & (pred == 1)).sum()); fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def gmm_pi(s):
    try:
        gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(s.reshape(-1, 1))
        return float(gm.weights_[np.argsort(gm.means_.ravel())][1])
    except Exception:
        return 0.1


def tau_gmm(s_cal, pi_s):
    p1 = gmm_pi(s_cal)
    return float(np.percentile(s_cal, (1 - min(p1, pi_s)) * 100))


def selftrain_threshold(s_cal, s_te):
    pi1 = gmm_pi(s_cal); tau = float(np.percentile(s_cal, (1 - pi1) * 100))
    for _ in range(6):
        pl = (s_te > tau).astype(int)
        if pl.sum() < 3 or (1 - pl).sum() < 3: break
        mu = [s_te[pl == k].mean() for k in [0, 1] if (pl == k).sum() > 3]
        if len(mu) < 2: break
        tau = float(np.percentile(s_te, (1 - pl.mean()) * 100))
    return tau


def paired_test(d):
    d = np.asarray(d, dtype=float); n = len(d)
    _, t_p = stats.ttest_1samp(d, 0.0)
    try: _, w_p = stats.wilcoxon(d, alternative="two-sided")
    except Exception: w_p = 1.0
    rng = np.random.RandomState(0)
    boot = np.array([d[rng.randint(0, n, n)].mean() for _ in range(BOOT_N)])
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return {"mean_diff": round(float(d.mean()), 4), "t_p": round(float(t_p), 6),
            "w_p": round(float(w_p), 6), "ci95": [round(ci[0], 4), round(ci[1], 4)],
            "n_pos": int((d > 0).sum()), "n": n,
            "sig_bonf": bool(t_p < ALPHA_BONF and w_p < ALPHA_BONF and ci[0] > 0)}


def load_ukdale():
    ud = pd.read_csv(os.path.join(DATA_U, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    agg = ud["aggregate"].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
    appl = {c: ud[c].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
            for c in ["washing_machine", "fridge", "microwave"]}
    return ud["datetime"].values, agg, appl


def load_redd(house, split):
    df = pd.read_csv(os.path.join(DATA_R, f"REDD_{house}_{split}.csv"), index_col=0)
    agg = df["aggregate_power"].values.astype(np.float64)
    # 设备列按实际存在取
    appl = {c: df[c].values.astype(np.float64) for c in df.columns
            if c in ["microwave", "fridge", "dish washer", "washing machine"]}
    return df.index, agg, appl


def main():
    dt, agg_s, appl_s = load_ukdale()
    ns = int((pd.Series(dt) < SRC_END).sum()); pp = W // 2; hi_s = len(agg_s) - pp - 1
    idx_src = np.arange(pp, min(hi_s, ns - pp - 1), 10)
    print(f"src_win={len(idx_src)}", flush=True)
    report = {"purpose": "V2 cross-house replication (UK-DALE source -> REDD house2/3 target)",
              "protocol": {"PI_STAR": PI_STAR, "Q_STAR": Q_STAR, "PI_SPARSE": PI_SPARSE,
                           "seeds": SEEDS, "pi_s_source": "UK-DALE house1 (target labels unused)",
                           "caveat": "REDD aggregate constructed (V0 audit: residual=0); relative comparison only"},
              "pairs": {}}
    # 源域模型与家庭无关: 每个设备只训练一次, 供 house2/house3 复用
    src_models = {}
    for app, col, pi_s in COMPS:
        src_col = {"fridge": "fridge", "microwave": "microwave", "washer": "washing_machine"}[app]
        # 与 nstep 一致: 限制源域窗口 5000 以保证可比性与 CPU 可运行
        keep_idx = idx_src
        if len(keep_idx) > 5000:
            sel = np.random.RandomState(0).choice(len(keep_idx), 5000, replace=False); sel.sort()
            keep_idx = keep_idx[sel]
        Xs = make_windows(agg_s, keep_idx); ys = appl_s[src_col][keep_idx]
        nv = int(0.15 * len(Xs)); Xtr, ytr, Xv, yv = Xs[:-nv], ys[:-nv], Xs[-nv:], ys[-nv:]
        alpha_app = 1.0 if pi_s >= PI_STAR else 0.0
        models = {}
        for seed in SEEDS:
            m0 = train(Net(0.0), Xtr, ytr, Xv, yv, seed)
            m1 = train(Net(1.0), Xtr, ytr, Xv, yv, seed) if alpha_app == 1.0 else None
            models[seed] = (m0, m1)
        src_models[app] = (models, alpha_app)
        print(f"[src] pretrained {app} alpha={alpha_app}", flush=True)
    for house in ["house2", "house3"]:
        _, agg_cal, appl_cal = load_redd(house, "train")
        _, agg_te, appl_te = load_redd(house, "test")
        pp2 = W // 2
        idx_cal = np.arange(pp2, len(agg_cal) - pp2 - 1, 60)
        idx_test = np.arange(pp2, len(agg_te) - pp2 - 1, 60)
        Xca_raw = make_windows(agg_cal, idx_cal)
        Xte_raw = make_windows(agg_te, idx_test)
        print(f"[{house}] cal={len(idx_cal)} test={len(idx_test)}", flush=True)
        for app, col, pi_s in COMPS:
            if col not in appl_te:
                print(f"  [{house}/{app}] absent, skip", flush=True); continue
            yte = appl_te[col][idx_test]
            yb = (yte > 10).astype(int)
            if yb.sum() < 5:
                print(f"  [{house}/{app}] too few positives ({yb.sum()}), skip", flush=True); continue
            models, alpha_app = src_models[app]
            rec = {"pi_s": pi_s, "alpha": alpha_app, "test_pos": int(yb.sum()),
                   "P1": [], "P2": [], "P3": [], "auc0": [], "auc1": []}
            for seed in SEEDS:
                m0, m1 = models[seed]
                s0_ca = predict(m0, Xca_raw); s0_te = predict(m0, Xte_raw)
                rec["auc0"].append(float(roc_auc_score(yb, s0_te)))
                # P1 原稿
                tau1 = tau_gmm(s0_ca, pi_s)
                rec["P1"].append(round(f1(yb, (s0_te > tau1).astype(int)), 4))
                # P3 selftrain
                tau3 = selftrain_threshold(s0_ca, s0_te)
                rec["P3"].append(round(f1(yb, (s0_te > tau3).astype(int)), 4))
                if alpha_app == 1.0:
                    s2_ca = predict(m1, Xca_raw); s2_te = predict(m1, Xte_raw)
                else:
                    s2_ca, s2_te = s0_ca, s0_te
                rec["auc1"].append(float(roc_auc_score(yb, s2_te)))
                # P2 N方法（规则同注册）
                tau2 = float(np.percentile(s2_te, Q_STAR * 100)) if pi_s < PI_SPARSE else tau_gmm(s2_ca, pi_s)
                rec["P2"].append(round(f1(yb, (s2_te > tau2).astype(int)), 4))
            d_p1 = np.array(rec["P2"]) - np.array(rec["P1"])
            d_p3 = np.array(rec["P2"]) - np.array(rec["P3"])
            rec["auc0_mean"] = round(float(np.mean(rec["auc0"])), 4)
            rec["auc1_mean"] = round(float(np.mean(rec["auc1"])), 4)
            rec["mean_P1"] = round(float(np.mean(rec["P1"])), 4)
            rec["mean_P2"] = round(float(np.mean(rec["P2"])), 4)
            rec["mean_P3"] = round(float(np.mean(rec["P3"])), 4)
            rec["P2_vs_P1"] = paired_test(d_p1)
            rec["P2_vs_P3"] = paired_test(d_p3)
            report["pairs"][f"{house}/{app}"] = rec
            print(f"  [{house}/{app}] pi_s={pi_s:.3f} auc0={rec['auc0_mean']:.3f} "
                  f"auc1={rec['auc1_mean']:.3f} P1={rec['mean_P1']:.3f} P2={rec['mean_P2']:.3f} "
                  f"P3={rec['mean_P3']:.3f} d(P2-P1)={rec['P2_vs_P1']}", flush=True)
    # 跨家庭复现判定：>=2 个 (家庭,设备) 对严格正向
    n_pass = sum(1 for r in report["pairs"].values()
                 if r["P2_vs_P1"]["sig_bonf"] and r["P2_vs_P1"]["mean_diff"] > 0)
    report["verdict"] = {
        "n_pairs_tested": len(report["pairs"]), "n_pairs_pass_strict": n_pass,
        "replication_supported": bool(n_pass >= 2),
        "caveat": "REDD constructed aggregate; relative-family comparison only, not real-world generalization",
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "v2_cross_house.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n===== VERDICT ===== pairs={len(report['pairs'])} pass={n_pass} "
          f"replication={report['verdict']['replication_supported']}", flush=True)


if __name__ == "__main__":
    main()
