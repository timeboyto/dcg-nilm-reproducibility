# -*- coding: utf-8 -*-
"""
补强验证 V7b: 未见设备/占空比反转的规则泛化（修正目标域正例不足）
============================================================================
V7 用 house3 test 作目标域时 microwave(2)/dishwasher(8) 正例太少无法评估。
V7b 改用 house2 test 作目标域(正例充足: microwave 3107 / dishwasher 552),
并双向展示"分支判定表"——同一设备名在不同源域下规则给出相反分支, 直接证明非查表。

源域=house3 train, 目标域=house2 test(无标签校准); 另记录 house2 train 作源域时的分支用于对比。
设备:
  - dishwasher : UK-DALE 没有的设备类型 -> 真正未见设备; 源域pi~0.0067 -> alpha=0/q0.99
  - microwave  : 源域house3 pi~0.005 -> alpha=0/q0.99; 但源域house2 pi~0.12 -> alpha=1/GMM
                 同一设备名不同源域走相反分支 -> 规则由源域统计量驱动, 非设备名查表
  - fridge     : 阳性对照, pi~0.27 -> alpha=1/GMM
规则完全锁定, 对照 P1/P2/P3, 15 seed, Bonferroni + 非重叠。
限制: REDD 构造aggregate, 只作相对比较。
"""
import os, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.mixture import GaussianMixture
from scipy import stats

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
DR = os.path.join(ROOT, "data", "redd")
OUT = os.path.join(HERE, "..", "results")
W, DS = 599, 3; L = len(range(0, W, DS))
SEEDS = list(range(15))
PI_STAR = 0.1; Q_STAR = 0.99; PI_SPARSE = 0.01
ALPHA_BONF = 0.05 / 3; BOOT_N = 2000
DEVICES = [("fridge", "fridge"), ("microwave", "microwave"), ("dishwasher", "dish washer")]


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


def mw(agg, idx):
    return np.stack([agg[i - W // 2: i - W // 2 + W: DS] for i in idx]).astype(np.float32)


def gmm_pi(s):
    try:
        gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(s.reshape(-1, 1))
        return float(gm.weights_[np.argsort(gm.means_.ravel())][1])
    except Exception:
        return 0.1


def tau_gmm(s_cal, pi_s):
    return float(np.percentile(s_cal, (1 - min(gmm_pi(s_cal), pi_s)) * 100))


def f1(yb, pred):
    tp = int(((yb == 1) & (pred == 1)).sum()); fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def paired_test(d):
    d = np.asarray(d, float); n = len(d)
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


def branch_of(pi_s):
    alpha = 1.0 if pi_s >= PI_STAR else 0.0
    tau = "q0.99" if pi_s < PI_SPARSE else "GMM"
    return {"alpha": alpha, "tau": tau}


def main():
    d_src = pd.read_csv(os.path.join(DR, "REDD_house3_train.csv"), index_col=0)  # 源域
    d_h2 = pd.read_csv(os.path.join(DR, "REDD_house2_train.csv"), index_col=0)   # 分支对比用
    d_te = pd.read_csv(os.path.join(DR, "REDD_house2_test.csv"), index_col=0)    # 目标域
    agg_s = d_src["aggregate_power"].values.astype(np.float64)
    agg_t = d_te["aggregate_power"].values.astype(np.float64)
    pp = W // 2
    idx_src = np.arange(pp, len(agg_s) - pp - 1, 10)
    if len(idx_src) > 5000:
        sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort()
        idx_src = idx_src[sel]
    idx_tgt = np.arange(pp, len(agg_t) - pp - 1, 60)
    nc = max(10, int(0.2 * len(idx_tgt))); idx_cal, idx_test = idx_tgt[:nc], idx_tgt[nc:]
    idx_non = np.arange(pp, len(agg_t) - pp - 1, W)
    Xs_all = mw(agg_s, idx_src)
    Xca = mw(agg_t, idx_cal); Xte = mw(agg_t, idx_test); Xn = mw(agg_t, idx_non)
    print(f"src={len(idx_src)} cal={len(idx_cal)} test={len(idx_test)} non={len(idx_non)}", flush=True)

    # 分支判定表: 同一设备在三个源域的 pi_s 与规则分支
    branch_table = {}
    for name, col in DEVICES:
        row = {}
        for tag, df in [("house3_train", d_src), ("house2_train", d_h2)]:
            ys = df[col].values.astype(np.float64)
            ii = np.arange(pp, len(ys) - pp - 1, 10)
            if len(ii) > 5000:
                sel = np.random.RandomState(0).choice(len(ii), 5000, replace=False); sel.sort(); ii = ii[sel]
            ys = ys[ii]; nv = int(0.15 * len(ys)); pi = float((ys[:-nv] > 10).mean())
            row[tag] = {"pi_s": round(pi, 4), **branch_of(pi)}
        branch_table[name] = row
    print("\n=== 分支判定表(同一设备不同源域 -> 规则自动分支) ===", flush=True)
    for name, row in branch_table.items():
        h3, h2 = row["house3_train"], row["house2_train"]
        print(f"  {name:12s} 源house3: pi={h3['pi_s']:.4f}->{h3['alpha']}/{h3['tau']}  "
              f"源house2: pi={h2['pi_s']:.4f}->{h2['alpha']}/{h2['tau']}", flush=True)

    report = {"purpose": "V7b unseen-device / duty-reversal rule generalization (fixed target)",
              "protocol": {"PI_STAR": PI_STAR, "Q_STAR": Q_STAR, "PI_SPARSE": PI_SPARSE,
                           "seeds": SEEDS, "source": "REDD house3 train",
                           "target": "REDD house2 test (labels unused for thresholds)",
                           "caveat": "constructed aggregate: relative comparison only"},
              "branch_table": branch_table, "devices": {}}
    for name, col in DEVICES:
        ys = d_src[col].values.astype(np.float64)[idx_src]
        nv = int(0.15 * len(ys)); Xtr, ytr, Xv, yv = Xs_all[:-nv], ys[:-nv], Xs_all[-nv:], ys[-nv:]
        pi_s = float((ytr > 10).mean()); br = branch_of(pi_s)
        alpha_app = br["alpha"]
        yte = d_te[col].values.astype(np.float64)[idx_test]; yb = (yte > 10).astype(int)
        yne = d_te[col].values.astype(np.float64)[idx_non]; ybn = (yne > 10).astype(int)
        if yb.sum() < 10:
            print(f"[{name}] test positives={yb.sum()} too few, skip", flush=True); continue
        rec = {"pi_s": round(pi_s, 4), "alpha": alpha_app, "tau_branch": br["tau"],
               "test_pos": int(yb.sum()), "P1": [], "P2": [], "P3": [], "P2_non": [], "P1_non": []}
        for seed in SEEDS:
            m0 = train(Net(0.0), Xtr, ytr, Xv, yv, seed)
            s0_ca = predict(m0, Xca); s0_te = predict(m0, Xte); s0_n = predict(m0, Xn)
            tau1 = tau_gmm(s0_ca, pi_s)
            rec["P1"].append(round(f1(yb, (s0_te > tau1).astype(int)), 4))
            rec["P1_non"].append(round(f1(ybn, (s0_n > tau1).astype(int)), 4))
            pi1 = gmm_pi(s0_ca); tau3 = float(np.percentile(s0_te, (1 - pi1) * 100))
            for _ in range(6):
                pl = (s0_te > tau3).astype(int)
                if pl.sum() < 3 or (1 - pl).sum() < 3: break
                mu = [s0_te[pl == k].mean() for k in [0, 1] if (pl == k).sum() > 3]
                if len(mu) < 2: break
                tau3 = float(np.percentile(s0_te, (1 - pl.mean()) * 100))
            rec["P3"].append(round(f1(yb, (s0_te > tau3).astype(int)), 4))
            if alpha_app == 1.0:
                m2 = train(Net(1.0), Xtr, ytr, Xv, yv, seed)
                s2_ca = predict(m2, Xca); s2_te = predict(m2, Xte); s2_n = predict(m2, Xn)
            else:
                s2_ca, s2_te, s2_n = s0_ca, s0_te, s0_n
            tau2 = float(np.percentile(s2_te, Q_STAR * 100)) if pi_s < PI_SPARSE else tau_gmm(s2_ca, pi_s)
            rec["P2"].append(round(f1(yb, (s2_te > tau2).astype(int)), 4))
            rec["P2_non"].append(round(f1(ybn, (s2_n > tau2).astype(int)), 4))
        d_p1 = np.array(rec["P2"]) - np.array(rec["P1"])
        non = np.array(rec["P2_non"]) - np.array(rec["P1_non"])
        rec["mean_P1"] = round(float(np.mean(rec["P1"])), 4)
        rec["mean_P2"] = round(float(np.mean(rec["P2"])), 4)
        rec["mean_P3"] = round(float(np.mean(rec["P3"])), 4)
        rec["P2_vs_P1"] = paired_test(d_p1)
        rec["nonoverlap"] = {"mean_diff": round(float(non.mean()), 4), "reversed": bool(non.mean() < -0.01)}
        report["devices"][name] = rec
        print(f"\n[{name}] pi_s={pi_s:.4f} alpha={alpha_app} branch={br['tau']} test_pos={yb.sum()} "
              f"P1={rec['mean_P1']:.3f} P2={rec['mean_P2']:.3f} P3={rec['mean_P3']:.3f} "
              f"d={rec['P2_vs_P1']} non={rec['nonoverlap']}", flush=True)
    n_pass = sum(1 for r in report["devices"].values()
                 if r["P2_vs_P1"]["sig_bonf"] and not r["nonoverlap"]["reversed"])
    mw_b = branch_table["microwave"]["house2_train"]
    mw_h = branch_table["microwave"]["house3_train"]
    report["verdict"] = {
        "n_devices_pass": n_pass, "n_devices_tested": len(report["devices"]),
        "duty_reversal_evidence": bool(mw_b["alpha"] != mw_h["alpha"]),
        "microwave_branch_h2": f"alpha={mw_b['alpha']}/{mw_b['tau']}",
        "microwave_branch_h3": f"alpha={mw_h['alpha']}/{mw_h['tau']}",
        "generalization_supported": bool(n_pass >= 2),
        "note": "同一microwave在不同源域走相反alpha分支=规则由源域统计量驱动非查表; "
                "dishwasher为UK-DALE未见设备; >=2设备严格正向=规则可泛化",
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "v7b_unseen_device_fixed.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n===== VERDICT ===== pass={n_pass}/{len(report['devices'])} "
          f"duty_reversal={report['verdict']['duty_reversal_evidence']} "
          f"generalization={report['verdict']['generalization_supported']}", flush=True)


if __name__ == "__main__":
    main()
