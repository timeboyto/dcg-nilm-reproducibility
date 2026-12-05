# -*- coding: utf-8 -*-
"""
补强验证 V5: 极稀疏设备 q 分位的 F1-能量权衡（零训练成本）
============================================================
背景: V4 发现 microwave 用 q=0.99 时 F1 上升但能量误差恶化 2.8x(误报激增)。
目的: 扫描 q in {0.95..0.997}, 找是否存在 F1 提升且能量误差不恶化的取值;
      若存在 -> 事前规则应改用该 q; 若不存在 -> 必须如实报告权衡, 不得只报F1。
复用 V1 的 15-seed 预测分数, 不训练、不写稿、不碰原实验。
"""
import os, json
import numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
RES = os.path.join(HERE, "..", "results")
DATA = os.path.join(ROOT, "data")
W = 599
SRC_END = pd.Timestamp("2017-03-01"); TGT_START = pd.Timestamp("2017-03-12")
z = np.load(os.path.join(RES, "v1_predictions.npz"))

def gmm_pi(s):
    try:
        gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(s.reshape(-1, 1))
        return float(gm.weights_[np.argsort(gm.means_.ravel())][1])
    except Exception:
        return 0.1

def prf(yb, pred):
    tp = int(((yb == 1) & (pred == 1)).sum()); fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)

def main():
    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = W // 2; hi = n - pp - 1
    ns = int((pd.Series(dt) < SRC_END).sum()); ng = int(((pd.Series(dt) >= SRC_END) & (pd.Series(dt) < TGT_START)).sum())
    idx_tgt = np.arange(ns + ng + pp, hi, 60); nc = max(10, int(0.2 * len(idx_tgt))); idx_test = idx_tgt[nc:]
    idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
    sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort(); idx_src = idx_src[sel]
    app = "microwave"; col = "microwave"
    y_app = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
    yte = y_app[idx_test]; yb = (yte > 10).astype(int)
    ys_src = y_app[idx_src]; nv = int(0.15 * len(ys_src)); ys_tr = ys_src[:-nv]
    pi_s = float((ys_tr > 10).mean()); p_on = float(np.median(ys_tr[ys_tr > 10]))
    s0 = z[f"{app}__s0_te"]; s0c = z[f"{app}__s0_ca"]; nseed = s0.shape[0]
    # P1 基线
    base_f1, base_e = [], []
    for i in range(nseed):
        tau1 = float(np.percentile(s0c[i], (1 - min(gmm_pi(s0c[i]), pi_s)) * 100))
        p1 = (s0[i] > tau1).astype(int)
        base_f1.append(prf(yb, p1)[2])
        base_e.append(abs(float((p1 * p_on).sum() - yte.sum())) / max(float(yte.sum()), 1e-9))
    bf1, be = float(np.mean(base_f1)), float(np.mean(base_e))
    print(f"P1 baseline (mlp+TQTC): F1={bf1:.4f} energy_err={be:.4f} p_on={p_on:.1f}", flush=True)
    rows = []
    for q in [0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.992, 0.995, 0.997]:
        f1s, es, precs, recs = [], [], [], []
        for i in range(nseed):
            tau = float(np.percentile(s0[i], q * 100))
            pred = (s0[i] > tau).astype(int)
            p, r, f = prf(yb, pred); precs.append(p); recs.append(r); f1s.append(f)
            es.append(abs(float((pred * p_on).sum() - yte.sum())) / max(float(yte.sum()), 1e-9))
        rows.append({"q": q, "f1": round(float(np.mean(f1s)), 4),
                     "precision": round(float(np.mean(precs)), 4),
                     "recall": round(float(np.mean(recs)), 4),
                     "energy_err": round(float(np.mean(es)), 4),
                     "f1_gain": round(float(np.mean(f1s)) - bf1, 4),
                     "energy_ratio": round(float(np.mean(es)) / be, 3),
                     "dual_positive": bool(float(np.mean(f1s)) > bf1 and float(np.mean(es)) <= be)})
        print(f"q={q:.3f} F1={rows[-1]['f1']:.3f}(+{rows[-1]['f1_gain']:.3f}) "
              f"P={rows[-1]['precision']:.3f} R={rows[-1]['recall']:.3f} "
              f"E={rows[-1]['energy_err']:.3f} ratio={rows[-1]['energy_ratio']:.2f} "
              f"dual={rows[-1]['dual_positive']}", flush=True)
    rep = {"purpose": "V5 q-F1/energy tradeoff for sparse appliance", "baseline": {
        "f1": round(bf1, 4), "energy_err": round(be, 4), "p_on": round(p_on, 2)},
        "scan": rows,
        "verdict": {
            "any_dual_positive": any(r["dual_positive"] for r in rows),
            "note": "dual_positive = F1高于P1 且 能量误差不高于P1"}}
    with open(os.path.join(RES, "v5_q_energy_tradeoff.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"\nVERDICT any_dual_positive={rep['verdict']['any_dual_positive']}", flush=True)

if __name__ == "__main__":
    main()
