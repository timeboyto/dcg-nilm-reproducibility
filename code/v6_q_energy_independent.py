# -*- coding: utf-8 -*-
"""
补强验证 V6: q 权衡规则的跨家庭独立确认
==========================================
问题: V5 在主测试集(UK-DALE house1)发现 q=0.995 使 microwave F1与能量误差双正向,
      但这是"看了结果后找的"。本实验在完全独立的 REDD house2/house3 上重做同一
      q 扫描, 检验:
        (a) q=0.995 是否仍双正向 -> 说明权衡准则跨数据集一致, 非主集噪声
        (b) 若不一致 -> 必须如实报告 q=0.99 的能量代价, 不得声称双正向
设定: 源域 UK-DALE house1 训练 microwave(alpha=0), 目标域 REDD house2/3 评估,
      只用 aggregate 无标签定阈值; π_s 来自源域。15 seed。
结果: 实验1/results/v6_q_energy_independent.json/.log
"""
import os, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.mixture import GaussianMixture

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
DU = os.path.join(ROOT, "data")
DR = os.path.join(ROOT, "data", "redd")
OUT = os.path.join(HERE, "..", "results")
W, DS = 599, 3; L = len(range(0, W, DS))
SRC_END = pd.Timestamp("2017-03-01"); SEEDS = list(range(15))
Q_GRID = [0.95, 0.97, 0.98, 0.985, 0.99, 0.992, 0.995, 0.997]

class Net(nn.Module):
    def __init__(self, alpha=0.0):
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

def prf(yb, pred):
    tp = int(((yb == 1) & (pred == 1)).sum()); fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def main():
    ud = pd.read_csv(os.path.join(DU, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = W // 2; hi = n - pp - 1
    ns = int((pd.Series(dt) < SRC_END).sum())
    idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
    sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort(); idx_src = idx_src[sel]
    agg_s = ud["aggregate"].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
    ys = ud["microwave"].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)[idx_src]
    nv = int(0.15 * len(ys)); Xtr, ytr, Xv, yv = mw(agg_s, idx_src)[:-nv], ys[:-nv], mw(agg_s, idx_src)[-nv:], ys[-nv:]
    pi_s = float((ytr > 10).mean()); p_on = float(np.median(ytr[ytr > 10]))
    models = [train(Net(0.0), Xtr, ytr, Xv, yv, s) for s in SEEDS]
    print(f"src pi_s={pi_s:.4f} p_on={p_on:.1f}", flush=True)
    report = {"purpose": "V6 independent cross-house confirmation of q-energy tradeoff",
              "caveat": "REDD constructed aggregate; relative comparison only", "houses": {}}
    for house in ["house2", "house3"]:
        dtr = pd.read_csv(os.path.join(DR, f"REDD_{house}_train.csv"), index_col=0)
        dte = pd.read_csv(os.path.join(DR, f"REDD_{house}_test.csv"), index_col=0)
        ac = dtr["aggregate_power"].values.astype(np.float64); ae = dte["aggregate_power"].values.astype(np.float64)
        ic = np.arange(W // 2, len(ac) - W // 2 - 1, 60); it = np.arange(W // 2, len(ae) - W // 2 - 1, 60)
        Xc = mw(ac, ic); Xt = mw(ae, it)
        yte = dte["microwave"].values.astype(np.float64)[it]; yb = (yte > 10).astype(int)
        if yb.sum() < 30:
            print(f"[{house}] microwave positives={yb.sum()} too few, skip", flush=True); continue
        preds = [(predict(m, Xc), predict(m, Xt)) for m in models]
        # P1 基线
        bf, be = [], []
        for sc, st in preds:
            tau1 = float(np.percentile(sc, (1 - min(gmm_pi(sc), pi_s)) * 100))
            p1 = (st > tau1).astype(int); bf.append(prf(yb, p1)[2])
            be.append(abs(float((p1 * p_on).sum() - yte.sum())) / max(float(yte.sum()), 1e-9))
        bf, be = float(np.mean(bf)), float(np.mean(be))
        rows = []
        for q in Q_GRID:
            fs, es = [], []
            for sc, st in preds:
                tau = float(np.percentile(st, q * 100)); pred = (st > tau).astype(int)
                fs.append(prf(yb, pred)[2])
                es.append(abs(float((pred * p_on).sum() - yte.sum())) / max(float(yte.sum()), 1e-9))
            mf, me = float(np.mean(fs)), float(np.mean(es))
            rows.append({"q": q, "f1": round(mf, 4), "energy_err": round(me, 4),
                         "f1_gain": round(mf - bf, 4), "energy_ratio": round(me / be, 3),
                         "dual_positive": bool(mf > bf and me <= be)})
            print(f"[{house}] q={q:.3f} F1={mf:.3f}(+{mf-bf:.3f}) E={me:.3f} "
                  f"ratio={me/be:.2f} dual={mf > bf and me <= be}", flush=True)
        report["houses"][house] = {"baseline": {"f1": round(bf, 4), "energy_err": round(be, 4)},
                                   "test_pos": int(yb.sum()), "scan": rows,
                                   "dual_at_q0995": next((r for r in rows if r["q"] == 0.995), None)}
    ok = sum(1 for h in report["houses"].values() if h.get("dual_at_q0995") and h["dual_at_q0995"]["dual_positive"])
    report["verdict"] = {"n_houses_dual_at_0995": ok,
                         "tradeoff_rule_independent": bool(ok >= 1),
                         "note": ">=1 independent house confirming q=0.995 dual-positive "
                                 "=> tradeoff rule not a main-set artifact"}
    with open(os.path.join(OUT, "v6_q_energy_independent.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nVERDICT houses_dual_at_0995={ok} independent={report['verdict']['tradeoff_rule_independent']}", flush=True)

if __name__ == "__main__":
    main()
