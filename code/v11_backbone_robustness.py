# -*- coding: utf-8 -*-
"""
V11: 强 backbone 叠加验证（回应转交外审"规则是否只在玩具3层CNN上成立"的质疑）
================================================================================
协议与 V9 完全相同（W=599, DS=3, 切分/seed/pi_s/阈值规则/统计），唯一变量是主干网络:
  - CNN  : V9 的 3 层 1D CNN（参照）
  - TCN  : 膨胀因果卷积 + 残差（NILM 常用强时序主干）
  - UNet : 1D U-Net 编码器-解码器 + skip（UNet-NILM 序列到点主干）

对每台设备分别训练 alpha=0 与 alpha=1 两个模型，按 V9 规则计算:
  P1 = alpha=0 表示 + GMM-min 阈值（原稿基线）
  P2 = DCG 规则（pi_s 选 alpha + pi_s 选阈值）
  P4 = 与 P2 同表示的 test 阈值扫 101 分位 oracle（上界，不用于选择）
  Otsu = 与 P2 同表示的 Otsu 阈值

判定（事前注册）:
  探针: 冰箱 P2 > P1 方向成立（alpha=1 表示在强主干上仍优于 alpha=0）。
  全量: 冰箱 P2-P1 配对符号翻转 p < 0.05/3 且 CI 下界 > 0 且 15/15 同号；
        且三设备无显著退化——满足则"DCG 规则 backbone 无关"成立，可增补手稿。
结果: 实验1/results/v11_backbone_robustness_{probe|full}.json/.log
"""
import os, sys, json, argparse, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v9_unified_all import (mw, gmm_pi, tau_gmm, f1, otsu, selftrain, train,
                            stats_all, W, DS, L, SRC_END, TGT_START, PI_STAR,
                            Q_STAR, PI_SPARSE, ALPHA_BONF, BOOT_N, DATA, OUT)

torch.set_num_threads(8)


# ---------- 强 backbone 定义（forward 均返回 (B,) 的中点预测，兼容 V9 的 train/predict） ----------
class NetTCN(nn.Module):
    """膨胀因果卷积 + 残差，序列到点读中点。"""
    def __init__(self, alpha, ch=32, levels=(1, 2, 4, 8), k=3):
        super().__init__(); self.alpha = float(alpha)
        self.inconv = nn.Conv1d(1, ch, 1)
        self.blocks = nn.ModuleList()
        for d in levels:
            pad = d * (k - 1) // 2
            self.blocks.append(nn.ModuleDict({
                "c1": nn.Conv1d(ch, ch, k, padding=pad, dilation=d),
                "c2": nn.Conv1d(ch, ch, k, padding=1, dilation=1),
            }))
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, x):
        c = x - x.mean(1, keepdim=True); sd = x.std(1, keepdim=True, unbiased=False) + 1e-5
        z = (c / (sd ** self.alpha)).unsqueeze(1)          # (B,1,L)
        h = F.relu(self.inconv(z))
        for b in self.blocks:
            h = F.relu(h + b["c2"](F.relu(b["c1"](h))))
        return self.out(h).squeeze(1)[:, L // 2]


class NetUNet(nn.Module):
    """1D U-Net（编码器-解码器 + skip），序列到点读中点。"""
    def __init__(self, alpha):
        super().__init__(); self.alpha = float(alpha)
        self.e1 = nn.Conv1d(1, 16, 5, padding=2)
        self.e2 = nn.Conv1d(16, 32, 5, stride=2, padding=2)
        self.e3 = nn.Conv1d(32, 64, 5, stride=2, padding=2)
        self.d3 = nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1)   # ->100ch32
        self.d2c = nn.Conv1d(64, 32, 3, padding=1)                     # skip e2(32)
        self.d2 = nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1)   # ->200ch16
        self.d1c = nn.Conv1d(32, 16, 3, padding=1)                     # skip e1(16)
        self.out = nn.Conv1d(16, 1, 3, padding=1)

    def forward(self, x):
        c = x - x.mean(1, keepdim=True); sd = x.std(1, keepdim=True, unbiased=False) + 1e-5
        z = (c / (sd ** self.alpha)).unsqueeze(1)
        e1 = F.relu(self.e1(z))                     # (B,16,200)
        e2 = F.relu(self.e2(e1))                    # (B,32,100)
        e3 = F.relu(self.e3(e2))                    # (B,64,50)
        h = F.relu(self.d3(e3))                     # (B,32,100)
        h = F.relu(self.d2c(torch.cat([h, e2], 1))) # (B,32,100)
        h = F.relu(self.d2(h))                      # (B,16,200)
        h = F.relu(self.d1c(torch.cat([h, e1], 1))) # (B,16,200)
        return self.out(h).squeeze(1)[:, L // 2]


from v9_unified_all import Net as NetCNN
BACKBONES = {"cnn": NetCNN, "tcn": NetTCN, "unet": NetUNet}


def predict(m, X):
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(X)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "full"], default="probe")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--backbones", default="tcn,unet")
    args = ap.parse_args()
    SEEDS = [int(s) for s in args.seeds.split(",")]
    bbs = [b for b in args.backbones.split(",") if b in BACKBONES]

    ud = pd.read_csv(os.path.join(DATA, "ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"] = pd.to_datetime(ud["datetime"]); ud = ud.sort_values("datetime").reset_index(drop=True)
    dt = ud["datetime"].values; n = len(ud); pp = W // 2; hi = n - pp - 1
    ns = int((pd.Series(dt) < SRC_END).sum()); ng = int(((pd.Series(dt) >= SRC_END) & (pd.Series(dt) < TGT_START)).sum())
    idx_src = np.arange(pp, min(hi, ns - pp - 1), 10)
    sel = np.random.RandomState(0).choice(len(idx_src), 5000, replace=False); sel.sort(); idx_src = idx_src[sel]
    idx_tgt = np.arange(ns + ng + pp, hi, 60); nc = max(10, int(0.2 * len(idx_tgt)))
    idx_cal, idx_test = idx_tgt[:nc], idx_tgt[nc:]
    agg = ud["aggregate"].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
    print(f"src={len(idx_src)} cal={len(idx_cal)} test={len(idx_test)} seeds={SEEDS} bb={bbs}", flush=True)

    APPS = [("fridge", "fridge"), ("washer", "washing_machine"), ("microwave", "microwave")]
    report = {"purpose": "V11 strong-backbone overlay (DCG rule is backbone-agnostic?)",
              "mode": args.mode, "protocol": {"W": W, "DS": DS, "PI_STAR": PI_STAR, "Q_STAR": Q_STAR,
              "PI_SPARSE": PI_SPARSE, "seeds": SEEDS, "backbones": bbs,
              "note": "identical to V9 except backbone; rule/pi_s/threshold unchanged"},
              "backbones": {}}

    for bb in bbs:
        NetCls = BACKBONES[bb]
        report["backbones"][bb] = {}
        for app, col in APPS:
            y = ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
            ys = y[idx_src]; nv = int(0.15 * len(ys))
            Xs = mw(agg, idx_src); Xtr, Xv = Xs[:-nv], Xs[-nv:]; ytr, yv = ys[:-nv], ys[-nv:]
            Xca = mw(agg, idx_cal); Xte = mw(agg, idx_test)
            yb = (y[idx_test] > 10).astype(int)
            pi = float((ytr > 10).mean()); alpha = 1.0 if pi >= PI_STAR else 0.0
            rec = {"pi_s": round(pi, 4), "alpha": alpha, "test_pos": int(yb.sum()),
                   "P1": [], "P2": [], "P4": [], "Otsu": [],
                   "fa_alpha0": [], "fa_alpha1": []}
            for seed in SEEDS:
                m0 = train(NetCls(0.0), Xtr, ytr, Xv, yv, seed)
                s0c = predict(m0, Xca); s0t = predict(m0, Xte)
                rec["fa_alpha0"].append(round(f1(yb, (s0t > tau_gmm(s0c, pi)).astype(int)), 4))
                t1 = tau_gmm(s0c, pi)
                rec["P1"].append(round(f1(yb, (s0t > t1).astype(int)), 4))
                if alpha == 1.0:
                    m1 = train(NetCls(1.0), Xtr, ytr, Xv, yv, seed)
                    s1c = predict(m1, Xca); s1t = predict(m1, Xte)
                else:
                    s1c, s1t = s0c, s0t
                rec["fa_alpha1"].append(round(f1(yb, (s1t > tau_gmm(s1c, pi)).astype(int)), 4))
                rec["Otsu"].append(round(f1(yb, (s1t > otsu(s1c)).astype(int)), 4))
                t2 = float(np.percentile(s1t, Q_STAR * 100)) if pi < PI_SPARSE else tau_gmm(s1c, pi)
                rec["P2"].append(round(f1(yb, (s1t > t2).astype(int)), 4))
                qs = np.unique(np.percentile(s1t, np.linspace(0, 100, 101)))
                rec["P4"].append(round(max(f1(yb, (s1t > t).astype(int)) for t in qs), 4))
            rec["mean"] = {k: round(float(np.mean(rec[k])), 4) for k in ["P1", "P2", "P4", "Otsu", "fa_alpha0", "fa_alpha1"]}
            if len(SEEDS) >= 5:
                rec["stats_P2_P1"] = stats_all(np.array(rec["P2"]) - np.array(rec["P1"]))
                if alpha == 1.0:
                    rec["stats_alpha1_alpha0_fa"] = stats_all(np.array(rec["fa_alpha1"]) - np.array(rec["fa_alpha0"]))
            report["backbones"][bb][app] = rec
            print(f"[{bb}/{app}] pi={pi:.4f} P1={rec['mean']['P1']} P2={rec['mean']['P2']} "
                  f"P4={rec['mean']['P4']} Otsu={rec['mean']['Otsu']} "
                  f"fa(a0)={rec['mean']['fa_alpha0']} fa(a1)={rec['mean']['fa_alpha1']}"
                  + (f" stat={rec['stats_P2_P1']}" if 'stats_P2_P1' in rec else ""), flush=True)

    # 判定
    verdict = {}
    for bb in bbs:
        fr = report["backbones"][bb].get("fridge", {})
        d = np.array(fr.get("P2", [])) - np.array(fr.get("P1", []))
        verdict[bb] = {
            "fridge_direction": bool(len(d) > 0 and d.mean() > 0),
            "fridge_delta": round(float(d.mean()), 4) if len(d) else None,
            "fridge_n_pos": int((d > 0).sum()),
        }
        if "stats_P2_P1" in fr:
            s = fr["stats_P2_P1"]
            verdict[bb]["fridge_sig_bonf"] = bool(s["p_exact"] < ALPHA_BONF and s["ci95"][0] > 0 and s["n_pos"] == s["n"])
    report["verdict"] = verdict
    print(f"\nVERDICT={verdict}", flush=True)

    name = f"v11_backbone_robustness_{args.mode}.json"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"saved {name}", flush=True)


if __name__ == "__main__":
    main()
