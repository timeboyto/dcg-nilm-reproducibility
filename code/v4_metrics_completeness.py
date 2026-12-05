# -*- coding: utf-8 -*-
"""
补强验证 V4: 指标完整性（precision/recall + 能量误差；零训练成本）
====================================================================
复用 V1 已保存的 15-seed 预测分数(实验1/results/v1_predictions.npz),
对 P1(原稿 mlp+TQTC) 与 P2(N方法) 计算:
  - precision / recall / F1（解释 F1 增益来源）
  - MAE(回归输出 vs 真实功率)
  - 能量误差: |sum(binary*p_on) - sum(P_true)| / sum(P_true)
  - 配对差值统计
不训练、不写稿、不碰原稿/原实验。结果: 实验1/results/v4_metrics_completeness.json
"""
import os, json
import numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
RES = os.path.join(HERE, "..", "results")
DATA = os.path.join(ROOT, "data")
W, DS = 599, 3
SRC_END = pd.Timestamp("2017-03-01"); TGT_START = pd.Timestamp("2017-03-12")
PI_STAR = 0.1; Q_STAR = 0.99; PI_SPARSE = 0.01
APPS = {"fridge": "fridge", "washer": "washing_machine", "microwave": "microwave"}
z = np.load(os.path.join(RES, "v1_predictions.npz"))

def gmm_pi(s):
    try:
        gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(s.reshape(-1, 1))
        return float(gm.weights_[np.argsort(gm.means_.ravel())][1])
    except Exception:
        return 0.1

def tau_gmm(s_cal, pi_s):
    return float(np.percentile(s_cal, (1 - min(gmm_pi(s_cal), pi_s)) * 100))

def prf(yb, pred):
    tp = int(((yb == 1) & (pred == 1)).sum()); fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}

def main():
    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = W // 2; hi = n - pp - 1
    ns = int((pd.Series(dt) < SRC_END).sum()); ng = int(((pd.Series(dt) >= SRC_END) & (pd.Series(dt) < TGT_START)).sum())
    idx_tgt = np.arange(ns + ng + pp, hi, 60)
    nc = max(10, int(0.2 * len(idx_tgt))); idx_test = idx_tgt[nc:]
    report = {"purpose": "V4 metric completeness (no training, reuse V1 predictions)", "apps": {}}
    for app, col in APPS.items():
        y_app = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
        yte = y_app[idx_test]; yb = (yte > 10).astype(int)
        s0 = z[f"{app}__s0_te"]; s1 = z[f"{app}__s1_te"]
        s0c = z[f"{app}__s0_ca"]; s1c = z[f"{app}__s1_ca"]
        nseed = s0.shape[0]
        # 与 nstep/V1 严格一致: 源域窗口限制 5000, pi_s 与 p_on 只在训练子集(前85%)上算
        idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
        if len(idx_src) > 5000:
            sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort()
            idx_src = idx_src[sel]
        ys_src = y_app[idx_src]; nv_src = int(0.15 * len(ys_src)); ys_tr = ys_src[:-nv_src]
        p_on = float(np.median(ys_tr[ys_tr > 10]))
        pi_s = float((ys_tr > 10).mean())
        alpha = 1.0 if pi_s >= PI_STAR else 0.0
        recs = {"P1": [], "P2": [], "mae_reg_P1": [], "mae_reg_P2": [],
                "energy_err_P1": [], "energy_err_P2": []}
        for i in range(nseed):
            st0, sc0 = s0[i], s0c[i]
            tau1 = tau_gmm(sc0, pi_s); pred1 = (st0 > tau1).astype(int)
            m1 = prf(yb, pred1); recs["P1"].append(m1)
            recs["mae_reg_P1"].append(round(float(np.mean(np.abs(st0 - yte))), 4))
            e1 = abs(float((pred1 * p_on).sum() - yte.sum())) / max(float(yte.sum()), 1e-9)
            recs["energy_err_P1"].append(round(e1, 4))
            if alpha == 1.0: st2, sc2 = s1[i], s1c[i]
            else: st2, sc2 = st0, sc0
            tau2 = float(np.percentile(st2, Q_STAR * 100)) if pi_s < PI_SPARSE else tau_gmm(sc2, pi_s)
            pred2 = (st2 > tau2).astype(int)
            m2 = prf(yb, pred2); recs["P2"].append(m2)
            recs["mae_reg_P2"].append(round(float(np.mean(np.abs(st2 - yte))), 4))
            e2 = abs(float((pred2 * p_on).sum() - yte.sum())) / max(float(yte.sum()), 1e-9)
            recs["energy_err_P2"].append(round(e2, 4))
        def mean_key(key, sub): return round(float(np.mean([r[sub] for r in recs[key]])), 4)
        report["apps"][app] = {
            "pi_s": round(pi_s, 4), "alpha": alpha, "test_pos": int(yb.sum()), "p_on": round(p_on, 2),
            "P1": {k: mean_key("P1", k) for k in ["precision", "recall", "f1"]},
            "P2": {k: mean_key("P2", k) for k in ["precision", "recall", "f1"]},
            "mae_reg": {"P1": round(float(np.mean(recs["mae_reg_P1"])), 4),
                        "P2": round(float(np.mean(recs["mae_reg_P2"])), 4)},
            "energy_err": {"P1": round(float(np.mean(recs["energy_err_P1"])), 4),
                           "P2": round(float(np.mean(recs["energy_err_P2"])), 4)},
            "detail_seed0": {"P1": recs["P1"][0], "P2": recs["P2"][0]},
        }
        a = report["apps"][app]
        print(f"{app:10s} P1 P/R/F1={a['P1']} P2 P/R/F1={a['P2']} "
              f"MAE {a['mae_reg']} E_err {a['energy_err']}", flush=True)
    with open(os.path.join(RES, "v4_metrics_completeness.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
