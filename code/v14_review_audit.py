# -*- coding: utf-8 -*-
"""V14: 回应外审 P1-2/P1-4/P1-7/P1-8/P2-4/P2-6 的可复算审计（零训练）

复用 V1 保存且与 V9 逐位一致的 15-seed 分数，严格重建 V9 窗口索引，计算:
  1) distinct ON events / 有效独立样本量；
  2) 时间分块 bootstrap 的 P2-P1 差与 CI；
  3) 非重叠窗绝对 F1 与 CI（从 V9 的 P1n/P2n）；
  4) E 的完整定义、p_on、阈值化状态能量误差 E 与回归分数能量误差 E_reg；
  5) theta∈{5,10,20,30} 的 pi_s/branch/F1 敏感性（分数固定，明确近似）；
  6) per-device oracle gate 上界（事后，用目标标签选 alpha/阈值组合）。
输出: ../results/v14_review_audit.json
"""
import os, json, itertools
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from v9_unified_all import (W, DS, L, SRC_END, TGT_START, SEEDS, PI_STAR,
                            Q_STAR, PI_SPARSE, DATA, OUT, APPS, mw,
                            gmm_pi, tau_gmm, f1, otsu, stats_all)

HERE = os.path.dirname(os.path.abspath(__file__))


def block_boot(diff, n_blocks=50, n_boot=2000, seed=0):
    """按时间连续块重采样的差值 CI（非独立窗 bootstrap）。"""
    d = np.asarray(diff, float)
    n = len(d)
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    blocks = [d[edges[i]:edges[i + 1]] for i in range(n_blocks)]
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_boot):
        pick = [blocks[rng.randint(n_blocks)] for _ in range(n_blocks)]
        means.append(np.concatenate(pick).mean())
    means = np.asarray(means)
    return {"mean": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(means, 2.5)), 4),
                     round(float(np.percentile(means, 97.5)), 4)],
            "n_blocks": n_blocks, "n_boot": n_boot}


def seed_boot(d, n_boot=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.RandomState(seed)
    m = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"mean": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(m, 2.5)), 4),
                     round(float(np.percentile(m, 97.5)), 4)]}


def events(yb):
    """连续正区间数量与窗数分布。"""
    y = np.asarray(yb, int)
    ch = np.diff(np.r_[0, y, 0])
    starts = np.where(ch == 1)[0]; ends = np.where(ch == -1)[0]
    lens = ends - starts
    return {"n_events": int(len(lens)), "n_pos_windows": int(y.sum()),
            "mean_windows_per_event": round(float(lens.mean()), 2) if len(lens) else 0,
            "max_windows_per_event": int(lens.max()) if len(lens) else 0,
            "effective_independent_units": int(len(lens))}


def main():
    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = W // 2; hi = n - pp - 1
    ns = int((pd.Series(dt) < SRC_END).sum())
    ng = int(((pd.Series(dt) >= SRC_END) & (pd.Series(dt) < TGT_START)).sum())
    idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
    sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort()
    idx_src = idx_src[sel]
    idx_tgt = np.arange(ns + ng + pp, hi, 60)
    nc = max(10, int(0.2 * len(idx_tgt)))
    idx_cal, idx_test = idx_tgt[:nc], idx_tgt[nc:]
    idx_non = np.arange(ns + ng + pp, hi, W)
    agg = ud["aggregate"].interpolate(limit_direction="both").bfill().ffill().values.astype(float)

    z = np.load(os.path.join(HERE, "..", "results", "v1_predictions.npz"))
    v9 = json.load(open(os.path.join(OUT, "v9_unified_all.json"), encoding="utf-8"))
    rep = {"purpose": "V14 review audit (zero training; V9-identical scores/index)",
           "protocol": {"W": W, "DS": DS, "source_step": 10, "target_step": 60,
                        "source_windows": 5000, "cal_frac": 0.2, "source_val_frac": 0.15,
                        "seed_count": len(SEEDS), "theta_main": 10,
                        "theta_probe": [5, 10, 20, 30]},
           "apps": {}}

    for app, col in APPS:
        y = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(float)
        ys = y[idx_src]; nv = int(0.15 * len(ys)); ytr = ys[:-nv]
        yb = (y[idx_test] > 10).astype(int)
        ybn = (y[idx_non] > 10).astype(int)
        p_on = float(np.median(ytr[ytr > 10]))
        pi = float((ytr > 10).mean())
        alpha = 1.0 if pi >= PI_STAR else 0.0
        s0c, s0t = z[f"{app}__s0_ca"], z[f"{app}__s0_te"]
        s1c, s1t = z[f"{app}__s1_ca"], z[f"{app}__s1_te"]
        rec = {"pi_s": round(pi, 4), "alpha_rule": alpha, "p_on_W": round(p_on, 2),
               "test_events": events(yb), "nonoverlap_events": events(ybn),
               "theta_sensitivity": {}, "oracle_gate": {}, "energy": {}, "block_boot": {}}

        P1, P2, P2r = [], [], []
        combos = {("s0", "gmm"): [], ("s0", "q99"): [], ("s1", "gmm"): [], ("s1", "q99"): []}
        for i, seed in enumerate(SEEDS):
            t1 = tau_gmm(s0c[i], pi)
            pred1 = (s0t[i] > t1).astype(int)
            P1.append(f1(yb, pred1))
            # V9 规则：alpha=0 时 s1 就是 s0（未训练独立 alpha=1 模型）
            rt, rc = (s1t[i], s1c[i]) if alpha == 1 else (s0t[i], s0c[i])
            if pi < PI_SPARSE:
                t2 = float(np.percentile(rt, Q_STAR * 100))
            else:
                t2 = tau_gmm(rc, pi)
            pred2 = (rt > t2).astype(int)
            P2.append(f1(yb, pred2))
            # E: thresholded states x constant source ON power
            E1 = float(abs(np.sum(p_on * pred1) - np.sum(y[idx_test])) / np.sum(y[idx_test]))
            E2 = float(abs(np.sum(p_on * pred2) - np.sum(y[idx_test])) / np.sum(y[idx_test]))
            # E_reg: continuous regressed state score x p_on (pseudo-energy)
            Er1 = float(abs(np.sum(p_on * np.clip(s0t[i], 0, 1)) - np.sum(y[idx_test])) / np.sum(y[idx_test]))
            Er2 = float(abs(np.sum(p_on * np.clip(rt, 0, 1)) - np.sum(y[idx_test])) / np.sum(y[idx_test]))
            rec["energy"].setdefault("E_P1", []).append(round(E1, 4))
            rec["energy"].setdefault("E_P2", []).append(round(E2, 4))
            rec["energy"].setdefault("E_reg_P1", []).append(round(Er1, 4))
            rec["energy"].setdefault("E_reg_P2", []).append(round(Er2, 4))
            for key, (sc, tc) in {"s0_gmm": (s0t[i], s0c[i]), "s0_q99": (s0t[i], s0t[i]),
                                  "s1_gmm": (s1t[i], s1c[i]), "s1_q99": (s1t[i], s1t[i])}.items():
                ts = tau_gmm(tc, pi) if key.endswith("gmm") else float(np.percentile(tc, Q_STAR * 100))
                combos[key.replace("_", " ", 1) if False else (key.split("_")[0], key.split("_")[1])].append(
                    f1(yb, (sc > ts).astype(int)))
            # theta sensitivity: labels changed, scores fixed (approximate)
            for theta in [5, 10, 20, 30]:
                pit = float((ytr > theta).mean())
                ybt = (y[idx_test] > theta).astype(int)
                a_t = 1.0 if pit >= PI_STAR else 0.0
                t1t = tau_gmm(s0c[i], pit)
                f1t = f1(ybt, (s0t[i] > t1t).astype(int))
                sc, tc = (s1t[i], s1c[i]) if a_t == 1 else (s0t[i], s0c[i])
                t2t = float(np.percentile(sc, Q_STAR * 100)) if pit < PI_SPARSE else tau_gmm(tc, pit)
                f2t = f1(ybt, (sc > t2t).astype(int))
                rec["theta_sensitivity"].setdefault(theta, {"pi_s": [], "branch_alpha1": [], "P1": [], "P2": []})
                rec["theta_sensitivity"][theta]["pi_s"].append(round(pit, 4))
                rec["theta_sensitivity"][theta]["branch_alpha1"].append(int(a_t))
                rec["theta_sensitivity"][theta]["P1"].append(round(f1t, 4))
                rec["theta_sensitivity"][theta]["P2"].append(round(f2t, 4))

        P1 = np.array(P1); P2 = np.array(P2)
        rec["block_boot"] = block_boot(P2 - P1)
        rec["nonoverlap_abs"] = {"P1_mean": round(float(np.mean(v9["apps"][app]["P1n"])), 4),
                                 "P2_mean": round(float(np.mean(v9["apps"][app]["P2n"])), 4),
                                 "P2_CI": seed_boot(np.array(v9["apps"][app]["P2n"])),
                                 "P1_CI": seed_boot(np.array(v9["apps"][app]["P1n"]))}
        for k in rec["energy"]:
            a = np.array(rec["energy"][k]); rec["energy"][k] = {"mean": round(float(a.mean()), 4),
                                                                "std": round(float(a.std(ddof=1)), 4)}
        for theta, d in rec["theta_sensitivity"].items():
            d["pi_s"] = round(float(np.mean(d["pi_s"])), 4)
            d["branch_alpha1_frac"] = round(float(np.mean(d["branch_alpha1"])), 3)
            d["P1"] = round(float(np.mean(d["P1"])), 4)
            d["P2"] = round(float(np.mean(d["P2"])), 4)
        per = {f"{k[0]}_{k[1]}": round(float(np.mean(v)), 4) for k, v in combos.items()}
        oracle = max(per, key=per.get)
        rec["oracle_gate"] = {"per_combo": per, "oracle": oracle, "oracle_f1": per[oracle],
                              "rule_f1": round(float(P2.mean()), 4),
                              "gap": round(float(per[oracle] - P2.mean()), 4),
                              "rule_equals_oracle": bool(oracle == ("s1_gmm" if alpha == 1 else "s0_gmm")),
                              "note": "post-hoc on 3 devices with target labels; upper bound only"}
        rec["seed_f1"] = {"P1": [round(float(x), 4) for x in P1], "P2": [round(float(x), 4) for x in P2]}
        rep["apps"][app] = rec
        print(f"[{app}] events={rec['test_events']['n_events']} p_on={p_on:.1f}W "
              f"blockCI={rec['block_boot']['ci95']} oracle={oracle}({per[oracle]:.4f}) rule={P2.mean():.4f} "
              f"theta={ [ (t,rec['theta_sensitivity'][t]['branch_alpha1_frac'],rec['theta_sensitivity'][t]['P2']) for t in (5,10,20,30) ] }",
              flush=True)

    p = os.path.join(OUT, "v14_review_audit.json")
    json.dump(rep, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", p)


if __name__ == "__main__":
    main()
