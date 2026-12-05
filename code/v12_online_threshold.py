# -*- coding: utf-8 -*-
"""
V12: 在线/滑窗阈值 go/no-go 实验（联席裁决指定的唯一本地可行决定性验证）
==========================================================================
问题: P2 的稀疏分支用 Q0.99(整个 test batch 分数) 作阈值 = transductive,
      读未来窗口 + 硬编码约1%正例率(真实仅0.47%)。本实验问:
      去掉 test-batch 依赖、改为只用"已到达历史"在线估计阈值后, 规则是否仍成立?

零训练: 复用 v1_predictions.npz 的 15-seed 预测(已核验与 V9 逐位一致)。
严格因果: 对测试序列第 t 个窗口, 阈值只用 t 之前的分数(可选加 calibration 分数),
          绝不读 t 及之后的 test 分数。三种在线估计:
  - online_full_history : tau_t = Q_q( calibration ∪ test[0:t] )
  - online_window       : tau_t = Q_q( 最近 W 个已到达分数, 不足用 calibration 补足 )
  - online_cal_only     : tau_t = Q_q( calibration ), 静态、完全 inductive(无 test 依赖)
对照:
  - batch_q99 (现状 P2) : Q0.99(全部 test 分数) — transductive 上界参照
  - P1                  : alpha=0 + GMM 阈值(原稿基线)

go/no-go 事前判定(写死, 不看结果再改):
  GO   = 至少一个在线变体相对 P1 在冰箱/微波任一设备上 F1 正向且 15 seeds 中 >=12 同号;
         且在线变体相对 batch_q99 的 F1 下降 <= 0.03(即去 transductive 代价可接受)。
  NOGO = 所有在线变体相对 P1 无稳定正向, 或相对 batch_q99 下降 > 0.03
         => 依用户底线"方法须更优否则换题", 该分支不成立。
结果: 实验1/results/v12_online_threshold.json/.log
"""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
RES = os.path.join(HERE, "..", "results")
DATA = os.path.join(ROOT, "data")
W, DS = 599, 3; Q_STAR = 0.99; PI_SPARSE = 0.01; PI_STAR = 0.1
z = np.load(os.path.join(RES, "v1_predictions.npz"))


def prf(yb, pred):
    tp = int(((yb == 1) & (pred == 1)).sum()); fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def energy_err(yte, pred, p_on):
    return abs(float((pred * p_on).sum() - yte.sum())) / max(float(yte.sum()), 1e-9)


def qtile(arr, q):
    return float(np.percentile(arr, q * 100)) if len(arr) else float("inf")


def online_scores(s_cal, s_te, q, mode, win=500):
    """返回逐窗口阈值数组(长度 T)，严格因果: 第t个只用< t 的 test 分数。"""
    T = len(s_te); taus = np.empty(T)
    if mode == "cal_only":
        tau = qtile(s_cal, q); taus[:] = tau; return taus
    if mode == "full_history":
        for t in range(T):
            hist = np.concatenate([s_cal, s_te[:t]]) if t > 0 else s_cal
            taus[t] = qtile(hist, q)
        return taus
    if mode == "window":
        for t in range(T):
            recent = s_te[max(0, t - win):t]
            hist = np.concatenate([s_cal, recent]) if len(recent) else s_cal
            # 滑窗比例: 近窗优先, calibration 作为稳定先验按 1:1 拼接
            taus[t] = qtile(hist, q)
        return taus
    raise ValueError(mode)


def main():
    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = W // 2; hi = n - pp - 1
    from_v = pd.Timestamp("2017-03-01"); to_v = pd.Timestamp("2017-03-12")
    ns = int((pd.Series(dt) < from_v).sum()); ng = int(((pd.Series(dt) >= from_v) & (pd.Series(dt) < to_v)).sum())
    idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
    sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort(); idx_src = idx_src[sel]
    idx_tgt = np.arange(ns + ng + pp, hi, 60); nc = max(10, int(0.2 * len(idx_tgt)))
    idx_test = idx_tgt[nc:]

    APPS = {"fridge": "fridge", "washer": "washing_machine", "microwave": "microwave"}
    report = {"purpose": "V12 online/causal threshold go-no-go (zero training, reuse V1=V9 predictions)",
              "protocol": {"Q_STAR": Q_STAR, "PI_SPARSE": PI_SPARSE, "causal": True,
                           "note": "tau_t uses only scores arrived before window t; batch_q99 is transductive reference",
                           "windows": [500, 1000, 2000]}, "apps": {}}

    for app, col in APPS.items():
        y = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
        ys = y[idx_src]; nv = int(0.15 * len(ys)); ys_tr = ys[:-nv]
        p_on = float(np.median(ys_tr[ys_tr > 10]))
        pi_s = float((ys_tr > 10).mean()); alpha = 1.0 if pi_s >= PI_STAR else 0.0
        yte = y[idx_test]; yb = (yte > 10).astype(int)
        s_te = z[f"{app}__s1_te"] if alpha == 1.0 else z[f"{app}__s0_te"]
        s_cal = z[f"{app}__s1_ca"] if alpha == 1.0 else z[f"{app}__s0_ca"]
        # 原稿基线 P1 恒用 alpha=0 表示(与 V9 口径一致, 不随规则表示变化)
        p1_te = z[f"{app}__s0_te"]; p1_cal = z[f"{app}__s0_ca"]
        nseed = s_te.shape[0]

        # 各策略逐 seed 的 F1 / precision / recall / energy
        strategies = ["P1", "batch_q99", "online_cal_only", "online_full_history",
                      "online_window_500", "online_window_1000", "online_window_2000"]
        recs = {s: [] for s in strategies}
        for i in range(nseed):
            st, sc = s_te[i], s_cal[i]
            # P1: alpha=0 表示 + GMM 阈值(复用 v4 口径, 与原稿基线一致)
            from sklearn.mixture import GaussianMixture
            try:
                gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(p1_cal[i].reshape(-1, 1))
                gpi = float(gm.weights_[np.argsort(gm.means_.ravel())][1])
            except Exception:
                gpi = 0.1
            tau1 = float(np.percentile(p1_cal[i], (1 - min(gpi, pi_s)) * 100))
            pred1 = (p1_te[i] > tau1).astype(int)
            m1 = prf(yb, pred1); m1["energy"] = round(energy_err(yte, pred1, p_on), 4)
            recs["P1"].append(m1)
            # batch_q99 (现状 P2 for sparse branch)
            tau_b = qtile(st, Q_STAR)
            pred_b = (st > tau_b).astype(int)
            mb = prf(yb, pred_b); mb["energy"] = round(energy_err(yte, pred_b, p_on), 4)
            recs["batch_q99"].append(mb)
            # 在线变体
            variants = {"online_cal_only": online_scores(sc, st, Q_STAR, "cal_only"),
                        "online_full_history": online_scores(sc, st, Q_STAR, "full_history")}
            for win in [500, 1000, 2000]:
                variants[f"online_window_{win}"] = online_scores(sc, st, Q_STAR, "window", win)
            for name, taus in variants.items():
                pred = (st > taus).astype(int)
                m = prf(yb, pred); m["energy"] = round(energy_err(yte, pred, p_on), 4)
                recs[name].append(m)

        summary = {}
        for name in strategies:
            summary[name] = {
                "f1": round(float(np.mean([r["f1"] for r in recs[name]])), 4),
                "precision": round(float(np.mean([r["precision"] for r in recs[name]])), 4),
                "recall": round(float(np.mean([r["recall"] for r in recs[name]])), 4),
                "energy_err": round(float(np.mean([r["energy"] for r in recs[name]])), 4),
            }
        # 配对: 在线 vs P1, 在线 vs batch
        def paired(a, b):
            d = np.array([x["f1"] for x in recs[a]]) - np.array([x["f1"] for x in recs[b]])
            return {"mean_diff": round(float(d.mean()), 4), "n_pos": int((d > 0).sum()), "n": len(d)}
        stats = {}
        for name in strategies:
            if name == "P1": continue
            stats[name] = {"vs_P1": paired(name, "P1"), "vs_batch": paired(name, "batch_q99")}
        report["apps"][app] = {"pi_s": round(pi_s, 4), "alpha": alpha, "test_pos": int(yb.sum()),
                               "p_on": round(p_on, 1), "summary": summary, "stats": stats}
        print(f"[{app}] pi={pi_s:.4f} test_pos={yb.sum()}", flush=True)
        for name in strategies:
            sm = summary[name]
            print(f"   {name:22s} F1={sm['f1']:.4f} P={sm['precision']:.4f} R={sm['recall']:.4f} "
                  f"E={sm['energy_err']:.4f} " + (f"vsP1={stats[name]['vs_P1']} vsBatch={stats[name]['vs_batch']}" if name in stats else ""), flush=True)

    # go/no-go 判定(只看稀疏设备 microwave —— 唯一用 test-batch Q0.99 的分支)
    mw = report["apps"]["microwave"]
    go = False; reasons = []
    for name in ["online_cal_only", "online_full_history", "online_window_500", "online_window_1000", "online_window_2000"]:
        vs_p1 = mw["stats"][name]["vs_P1"]; vs_b = mw["stats"][name]["vs_batch"]
        if vs_p1["mean_diff"] > 0 and vs_p1["n_pos"] >= 12 and vs_b["mean_diff"] >= -0.03:
            go = True; reasons.append(name)
    report["verdict"] = {"GO": bool(go), "passing_variants": reasons,
                         "criterion": "sparse-branch online variant: vs P1 F1>0 and >=12/15 seeds positive AND vs batch_q99 drop<=0.03"}
    print(f"\nVERDICT GO={go} passing={reasons}", flush=True)
    with open(os.path.join(RES, "v12_online_threshold.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("saved v12_online_threshold.json", flush=True)


if __name__ == "__main__":
    main()
