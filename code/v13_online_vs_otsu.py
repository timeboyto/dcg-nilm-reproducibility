# -*- coding: utf-8 -*-
"""
V13: 在线阈值 vs Otsu 配对检验（算法专家指定的最后闭环, 零训练）
==================================================================
背景: V12 证明去 transductive 后稀疏分支仍成立(GO), 但三专家复审一致指出
      "相对 Otsu 无稳定优势"是最后死穴。本实验在同一批 V9/V1 同款 15-seed 预测上,
      把在线阈值与 Otsu 做配对检验, 回答: 在线版是否显著优于经典 Otsu?

诚实声明: 这是同一 15 seeds 的再分析(非独立样本), 属探索性闭环, 不是独立确认;
          统计用 Bonferroni/精确符号翻转, 且明确 p 下界语义。
Otsu 口径: 在与 P2 相同的规则选择表示上, 对 calibration 分数算 Otsu(与 V9 一致)。

事前判定:
  若微波 online 变体 vs Otsu 配对 mean_diff>0 且 n_pos>=12 且 Bonferroni 显著 -> 阈值分支相对 Otsu 有增益
  否则 -> 阈值分支与 Otsu 相当/更差, 贡献重心须移到表示层(冰箱 P1=0.364 强证据)
结果: 实验1/results/v13_online_vs_otsu.json/.log
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)
from v9_unified_all import stats_all, otsu, Q_STAR, PI_STAR, PI_SPARSE, ALPHA_BONF
from v12_online_threshold import online_scores, prf, qtile

z = np.load(os.path.join(RES, "v1_predictions.npz"))

# 从 V9 读 pi_s / alpha / p_on（保持口径一致）
v9 = json.load(open(os.path.join(RES, "v9_unified_all.json"), encoding="utf-8"))
APPS = {"fridge": "fridge", "washer": "washing_machine", "microwave": "microwave"}


def main():
    # 复用 V12 的 y 构造：从 v12 json 拿不到 y, 这里重建(与 V12 完全相同)
    import pandas as pd
    ROOT = os.path.join(HERE, "..")
    DATA = os.path.join(ROOT, "data")
    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = 599 // 2; hi = n - pp - 1
    fv = pd.Timestamp("2017-03-01"); tv = pd.Timestamp("2017-03-12")
    ns = int((pd.Series(dt) < fv).sum()); ng = int(((pd.Series(dt) >= fv) & (pd.Series(dt) < tv)).sum())
    idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
    sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort(); idx_src = idx_src[sel]
    idx_tgt = np.arange(ns + ng + pp, hi, 60); nc = max(10, int(0.2 * len(idx_tgt))); idx_test = idx_tgt[nc:]

    report = {"purpose": "V13 online-vs-Otsu paired test (final closure, zero training)",
              "protocol": {"same_15_seeds_as_V9": True, "independent_sample": False,
                           "exploratory": True, "otsu_on": "calibration scores, rule-selected representation",
                           "bonf_alpha": ALPHA_BONF}, "apps": {}}

    for app, col in APPS.items():
        v9a = v9["apps"][app]; pi_s = v9a["pi_s"]; alpha = v9a["alpha"]
        y = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
        ys = y[idx_src]; nv = int(0.15 * len(ys)); p_on = float(np.median(ys[:-nv][ys[:-nv] > 10]))
        yte = y[idx_test]; yb = (yte > 10).astype(int)
        s_te = z[f"{app}__s1_te"] if alpha == 1.0 else z[f"{app}__s0_te"]
        s_cal = z[f"{app}__s1_ca"] if alpha == 1.0 else z[f"{app}__s0_ca"]
        nseed = s_te.shape[0]

        # Otsu F1(逐 seed, calibration 分数上算阈值)
        otsu_f1 = []
        for i in range(nseed):
            pred = (s_te[i] > otsu(s_cal[i])).astype(int)
            otsu_f1.append(prf(yb, pred)["f1"])
        otsu_f1 = np.array(otsu_f1)

        # 在线变体 F1(逐 seed)
        variants = {
            "online_cal_only": [online_scores(s_cal[i], s_te[i], Q_STAR, "cal_only") for i in range(nseed)],
            "online_full_history": [online_scores(s_cal[i], s_te[i], Q_STAR, "full_history") for i in range(nseed)],
            "online_window_1000": [online_scores(s_cal[i], s_te[i], Q_STAR, "window", 1000) for i in range(nseed)],
        }
        var_f1 = {}
        for name, taus_list in variants.items():
            var_f1[name] = np.array([prf(yb, (s_te[i] > taus_list[i]).astype(int))["f1"] for i in range(nseed)])

        stats = {}
        for name, f1 in var_f1.items():
            d = f1 - otsu_f1
            s = stats_all(d)
            stats[name] = {"mean_diff": s["mean_diff"], "n_pos": s["n_pos"], "n": s["n"],
                           "ci95": s["ci95"], "p_exact": s["p_exact"],
                           "sig_bonf": bool(s["p_exact"] < ALPHA_BONF and s["ci95"][0] > 0)}
        report["apps"][app] = {"pi_s": pi_s, "alpha": alpha, "test_pos": int(yb.sum()),
                               "otsu_f1_mean": round(float(otsu_f1.mean()), 4),
                               "otsu_f1": [round(float(x), 4) for x in otsu_f1], "vs_otsu": stats}
        print(f"[{app}] pi={pi_s} otsu={otsu_f1.mean():.4f}", flush=True)
        for name, s in stats.items():
            print(f"   {name:22s} mean_diff={s['mean_diff']:+.4f} n_pos={s['n_pos']}/{s['n']} "
                  f"CI={s['ci95']} p_exact={s['p_exact']} sig_bonf={s['sig_bonf']}", flush=True)

    mw = report["apps"]["microwave"]["vs_otsu"]
    go = any(s["mean_diff"] > 0 and s["n_pos"] >= 12 and s["sig_bonf"] for s in mw.values())
    report["verdict"] = {"online_beats_otsu_on_sparse": bool(go),
                         "criterion": "microwave online-vs-Otsu: mean_diff>0 & >=12/15 & Bonferroni-significant",
                         "interpretation": "GO -> threshold branch has gain over Otsu; NOGO -> contribution重心移到表示层"}
    print(f"\nVERDICT online_beats_otsu_on_sparse={go}", flush=True)
    with open(os.path.join(RES, "v13_online_vs_otsu.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("saved v13_online_vs_otsu.json", flush=True)


if __name__ == "__main__":
    main()
