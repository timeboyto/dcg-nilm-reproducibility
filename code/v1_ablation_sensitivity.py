# -*- coding: utf-8 -*-
"""
补强验证 V1: 机制归因消融 + 参数敏感性（事前设计，回应"归因过强/挑工具"质疑）
================================================================================
核心问题: N方法的两个"条件化规则"是真的必要机制, 还是事后挑出来的工程组合?

设计（一次训练, 多规则复用）:
  每个设备训练 alpha=0 与 alpha=1 两个冻结回归器(15 seed), 保存 test/cal/non 预测分数。
  然后对预测分数施加 4种alpha规则 x 4种阈值规则 = 16种组合, 全部用同一批预测,
  无额外训练 -> 公平比较。

  alpha 规则:
    R_rule : alpha=1 if pi_s>=0.1 else 0       [N方法, 注册规则]
    R_all0 : alpha=0 for all                    [原稿表征]
    R_all1 : alpha=1 for all                    [全归一化]
    R_flip : alpha=0 if pi_s>=0.1 else 1        [故意反转: 证伪实验]
  阈值规则:
    T_rule : tau=q0.99(s_te) if pi_s<0.01 else gmm_min(s_cal)  [N方法, 注册规则]
    T_allq : tau=q0.99(s_te) for all
    T_allg : tau=gmm_min(s_cal) for all         [原稿决策]
    T_flip : tau=gmm_min(s_cal) if pi_s<0.01 else q0.99(s_te)  [故意反转]

  证伪判据(必须成立, 否则机制归因不成立):
    F1[N方法(R_rule,T_rule)] 显著 > F1[R_flip,T_rule]  (表征规则必要)
    F1[N方法(R_rule,T_rule)] 显著 > F1[R_rule,T_flip]  (阈值规则必要)
  敏感性:
    pi* in {0.02,0.05,0.1,0.2,0.3} -> alpha规则在宽区间是否稳定
    q   in {0.95,0.97,0.98,0.99,0.995} -> 高分位是否为孤立尖峰

不写稿、不碰原稿/原实验。结果: 实验1/results/v1_ablation_sensitivity.json/.npz/.log
"""
import os, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score
from scipy import stats

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data"); OUT = os.path.join(HERE, "..", "results")
W, DS = 599, 3; L = len(range(0, W, DS))
SRC_END = pd.Timestamp("2017-03-01"); TGT_START = pd.Timestamp("2017-03-12")
SEEDS = list(range(15))
ALPHA_BONF = 0.05 / 3
BOOT_N = 2000
PI_STAR = 0.1; Q_STAR = 0.99; PI_SPARSE = 0.01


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


def load():
    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    agg = ud["aggregate"].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
    appl = {c: ud[c].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
            for c in ["washing_machine", "fridge", "microwave"]}
    return ud["datetime"].values, agg, appl


def make_windows(agg, y_app, idx, max_n=None):
    idx = np.asarray(idx)
    if max_n is not None and len(idx) > max_n:
        sel = np.random.RandomState(0).choice(len(idx), max_n, replace=False); sel.sort(); idx = idx[sel]
    X = np.stack([agg[i - W // 2: i - W // 2 + W: DS] for i in idx]).astype(np.float32)
    return X, y_app[idx].astype(np.float32)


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


def get_s(pi_s, s0_te, s1_te, s0_ca, s1_ca, alpha_name, tau_name, q=Q_STAR):
    """按 alpha_name/tau_name 选预测分数与阈值(纯函数,无训练)"""
    if alpha_name == "R_rule": a1 = pi_s >= PI_STAR
    elif alpha_name == "R_all0": a1 = False
    elif alpha_name == "R_all1": a1 = True
    elif alpha_name == "R_flip": a1 = pi_s < PI_STAR
    else: raise ValueError(alpha_name)
    s_te = s1_te if a1 else s0_te
    s_ca = s1_ca if a1 else s0_ca
    if tau_name == "T_rule":
        tau = float(np.percentile(s_te, q * 100)) if pi_s < PI_SPARSE else tau_gmm(s_ca, pi_s)
    elif tau_name == "T_allq":
        tau = float(np.percentile(s_te, q * 100))
    elif tau_name == "T_allg":
        tau = tau_gmm(s_ca, pi_s)
    elif tau_name == "T_flip":
        tau = tau_gmm(s_ca, pi_s) if pi_s < PI_SPARSE else float(np.percentile(s_te, q * 100))
    else: raise ValueError(tau_name)
    return s_te, tau


def main():
    dt, agg, appl = load(); dts = pd.Series(dt); n = len(agg); pp = W // 2; hi = n - pp - 1
    ns = int((dts < SRC_END).sum()); ng = int(((dts >= SRC_END) & (dts < TGT_START)).sum())
    idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
    idx_tgt = np.arange(ns + ng + pp, hi, 60)
    nc = max(10, int(0.2 * len(idx_tgt))); idx_cal, idx_test = idx_tgt[:nc], idx_tgt[nc:]
    print(f"cal={len(idx_cal)} test={len(idx_test)} seeds={len(SEEDS)}", flush=True)
    report = {"purpose": "V1 mechanism ablation + sensitivity (pre-registered falsification)",
              "protocol": {"PI_STAR": PI_STAR, "Q_STAR": Q_STAR, "PI_SPARSE": PI_SPARSE,
                           "seeds": SEEDS, "source": "UK-DALE house1 real aggregate"},
              "apps": {}}
    # 存预测分数供复用
    preds = {}
    configs = [("fridge", "fridge"), ("washer", "washing_machine"), ("microwave", "microwave")]
    for app, col in configs:
        y_app = appl[col]
        Xs, ys = make_windows(agg, y_app, idx_src, max_n=5000)
        nv = int(0.15 * len(Xs)); Xtr, ytr, Xv, yv = Xs[:-nv], ys[:-nv], Xs[-nv:], ys[-nv:]
        Xca, _ = make_windows(agg, y_app, idx_cal)
        Xte, yte = make_windows(agg, y_app, idx_test)
        pi_s = float((ytr > 10).mean()); yb = (yte > 10).astype(int)
        d = {"pi_s": pi_s, "test_pos": int(yb.sum()),
             "s0_te": [], "s1_te": [], "s0_ca": [], "s1_ca": [], "auc0": [], "auc1": []}
        for seed in SEEDS:
            m0 = train(Net(0.0), Xtr, ytr, Xv, yv, seed)
            m1 = train(Net(1.0), Xtr, ytr, Xv, yv, seed)
            d["s0_te"].append(predict(m0, Xte)); d["s1_te"].append(predict(m1, Xte))
            d["s0_ca"].append(predict(m0, Xca)); d["s1_ca"].append(predict(m1, Xca))
            d["auc0"].append(float(roc_auc_score(yb, d["s0_te"][-1])) if yb.sum() > 0 else 0.5)
            d["auc1"].append(float(roc_auc_score(yb, d["s1_te"][-1])) if yb.sum() > 0 else 0.5)
        preds[app] = d
        print(f"[{app}] pi_s={pi_s:.4f} test_pos={yb.sum()} "
              f"auc0={np.mean(d['auc0']):.3f} auc1={np.mean(d['auc1']):.3f}", flush=True)

    # 4x4 消融矩阵
    a_names = ["R_rule", "R_all0", "R_all1", "R_flip"]
    t_names = ["T_rule", "T_allq", "T_allg", "T_flip"]
    for app, d in preds.items():
        yb = None; dt2, agg2, appl2 = None, None, None
        # 重新取 yb（与上面同一 idx_test）
        _, _, applx = load(); y_app = applx[{"fridge":"fridge","washer":"washing_machine","microwave":"microwave"}[app]]
        yb = (y_app[idx_test] > 10).astype(int)
        pi_s = d["pi_s"]
        grid = {}
        for an in a_names:
            for tn in t_names:
                fs = []
                for i, seed in enumerate(SEEDS):
                    s_te, tau = get_s(pi_s, s0_te=d["s0_te"][i], s1_te=d["s1_te"][i],
                                      s0_ca=d["s0_ca"][i], s1_ca=d["s1_ca"][i],
                                      alpha_name=an, tau_name=tn)
                    fs.append(round(f1(yb, (s_te > tau).astype(int)), 4))
                grid[f"{an}|{tn}"] = fs
        d["ablation_grid"] = {k: round(float(np.mean(v)), 4) for k, v in grid.items()}
        # 证伪检验
        base = np.array(grid["R_rule|T_rule"])
        tests = {}
        for an in ["R_all0", "R_all1", "R_flip"]:
            tests[f"alpha:{an}"] = paired_test(base - np.array(grid[f"{an}|T_rule"]))
        for tn in ["T_allq", "T_allg", "T_flip"]:
            tests[f"tau:{tn}"] = paired_test(base - np.array(grid[f"R_rule|{tn}"]))
        d["falsification"] = tests
        # pi* 敏感性（只改 alpha 阈值, 阈值规则固定 T_rule）
        pisens = {}
        for pstar in [0.02, 0.05, 0.1, 0.2, 0.3]:
            fs = []; n1 = 0
            for i, seed in enumerate(SEEDS):
                a1 = pi_s >= pstar
                n1 += int(a1)
                s_te = d["s1_te"][i] if a1 else d["s0_te"][i]
                s_ca = d["s1_ca"][i] if a1 else d["s0_ca"][i]
                tau = float(np.percentile(s_te, Q_STAR * 100)) if pi_s < PI_SPARSE else tau_gmm(s_ca, pi_s)
                fs.append(round(f1(yb, (s_te > tau).astype(int)), 4))
            pisens[str(pstar)] = {"alpha1": bool(n1 > 0), "mean_f1": round(float(np.mean(fs)), 4)}
        d["pi_star_sensitivity"] = pisens
        # q 敏感性（阈值规则 T_rule, pi_s<0.01 分支改 q）
        qsens = {}
        if pi_s < PI_SPARSE:
            for q in [0.95, 0.97, 0.98, 0.99, 0.995]:
                fs = []
                for i, seed in enumerate(SEEDS):
                    s_te = d["s0_te"][i]
                    tau = float(np.percentile(s_te, q * 100))
                    fs.append(round(f1(yb, (s_te > tau).astype(int)), 4))
                qsens[str(q)] = round(float(np.mean(fs)), 4)
            d["q_sensitivity"] = qsens
        report["apps"][app] = {
            "pi_s": pi_s, "test_pos": int(yb.sum()),
            "auc0": round(float(np.mean(d["auc0"])), 4), "auc1": round(float(np.mean(d["auc1"])), 4),
            "ablation_grid_mean": d["ablation_grid"], "falsification": tests,
            "pi_star_sensitivity": pisens, "q_sensitivity": d.get("q_sensitivity", {}),
        }
        print(f"\n=== {app} ablation (mean F1) ===", flush=True)
        for an in a_names:
            print(f"  {an:8s} " + " ".join(f"{tn}={d['ablation_grid'][an+'|'+tn]:.3f}" for tn in t_names), flush=True)
        print(f"  falsify alpha_flip: {tests['alpha:R_flip']}", flush=True)
        print(f"  falsify tau_flip:   {tests['tau:T_flip']}", flush=True)

    # 总判定
    verdict = {}
    for app, r in report["apps"].items():
        af = r["falsification"]["alpha:R_flip"]
        tf = r["falsification"]["tau:T_flip"]
        verdict[app] = {"alpha_necessary": bool(af["mean_diff"] > 0 and af["sig_bonf"]),
                        "tau_necessary": bool(tf["mean_diff"] > 0 and tf["sig_bonf"])}
    n_alpha = sum(v["alpha_necessary"] for v in verdict.values())
    n_tau = sum(v["tau_necessary"] for v in verdict.values())
    report["verdict"] = {"per_app": verdict, "n_alpha_necessary": n_alpha, "n_tau_necessary": n_tau,
                         "mechanism_attribution_supported": bool(n_alpha >= 2 and n_tau >= 2),
                         "note": "需>=2设备同时证伪失败(alpha_flip与tau_flip显著更差)才算机制归因成立"}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "v1_ablation_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    # 保存预测分数供后续复用
    np.savez(os.path.join(OUT, "v1_predictions.npz"),
             **{f"{app}__{k}": np.array(v) for app, d in preds.items() for k, v in d.items()
                if isinstance(v, list) and len(v) and isinstance(v[0], np.ndarray)})
    print(f"\n===== VERDICT ===== n_alpha={n_alpha} n_tau={n_tau} "
          f"mechanism_supported={report['verdict']['mechanism_attribution_supported']}", flush=True)


if __name__ == "__main__":
    main()
