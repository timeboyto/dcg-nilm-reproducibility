# -*- coding: utf-8 -*-
"""
补强 V9: 完全统一的数据重算（回应二轮评审"Table1微波炉行混数"硬伤）
====================================================================
用一套15-seed训练, 生成全部统计量, 使 Table1/2/5 从单一数据源出:
  P1/P2/P3/oracle 逐seed + 配对t/Wilcoxon/bootstrap CI/精确置换/非重叠
  与 v8 同表征 oracle/Otsu/RevIN 口径一致。
数据切分/模型/训练参数与 nstep_decisive.py 完全相同。
结果: 实验1/results/v9_unified_all.json/.log
"""
import os, json, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.mixture import GaussianMixture
from scipy import stats

torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(HERE, "..", "results")
W, DS = 599, 3; L = len(range(0, W, DS))
SRC_END = pd.Timestamp("2017-03-01"); TGT_START = pd.Timestamp("2017-03-12")
SEEDS = list(range(15))
PI_STAR = 0.1; Q_STAR = 0.99; PI_SPARSE = 0.01
ALPHA_BONF = 0.05/3; BOOT_N = 2000
APPS = [("fridge", "fridge"), ("washer", "washing_machine"), ("microwave", "microwave")]


class Net(nn.Module):
    def __init__(self, alpha):
        super().__init__(); self.alpha = float(alpha)
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 1, 3, padding=1))
    def forward(self, x):
        c = x - x.mean(1, keepdim=True); sd = x.std(1, keepdim=True, unbiased=False)+1e-5
        z = c/(sd**self.alpha)
        return self.net(z.unsqueeze(1)).squeeze(1)[:, L//2]

def train(m, X, y, Xv, yv, seed, epochs=18):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    xt, yt = torch.tensor(X), torch.tensor(y); xv, yvt = torch.tensor(Xv), torch.tensor(yv)
    best, bst, wait = float("inf"), None, 0; bs = 256; n = len(xt)
    for ep in range(epochs):
        m.train(); perm = np.random.RandomState(seed+ep).permutation(n)
        for i in range(0, n, bs):
            j = perm[i:i+bs]; opt.zero_grad(); ((m(xt[j])-yt[j])**2).mean().backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = float(((m(xv)-yvt)**2).mean())
        if vl < best-1e-6: best, wait, bst = vl, 0, {k:v.clone() for k,v in m.state_dict().items()}
        else:
            wait += 1
            if wait>=5: break
    m.load_state_dict(bst); return m

def predict(m, X):
    m.eval()
    with torch.no_grad(): return m(torch.tensor(X)).numpy()

def mw(agg, idx):
    return np.stack([agg[i-W//2:i-W//2+W:DS] for i in idx]).astype(np.float32)

def gmm_pi(s):
    try:
        gm = GaussianMixture(2, random_state=0, n_init=3, reg_covar=1e-4).fit(s.reshape(-1,1))
        return float(gm.weights_[np.argsort(gm.means_.ravel())][1])
    except Exception: return 0.1

def tau_gmm(s, pi): return float(np.percentile(s, (1-min(gmm_pi(s),pi))*100))

def f1(yb, pred):
    tp=int(((yb==1)&(pred==1)).sum()); fp=int(((yb==0)&(pred==1)).sum()); fn=int(((yb==1)&(pred==0)).sum())
    return 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0.0

def selftrain(s_cal, s_te):
    p1=gmm_pi(s_cal); tau=float(np.percentile(s_cal,(1-p1)*100))
    for _ in range(6):
        pl=(s_te>tau).astype(int)
        if pl.sum()<3 or (1-pl).sum()<3: break
        if len([s_te[pl==k].mean() for k in [0,1] if (pl==k).sum()>3])<2: break
        tau=float(np.percentile(s_te,(1-pl.mean())*100))
    return tau

def otsu(s):
    h,e=np.histogram(s,bins=256); h=h.astype(float); h/=h.sum()
    om=np.cumsum(h); mu=np.cumsum(h*e[:-1]); mt=mu[-1]
    den=om*(1-om); vb=np.where(den>0,(mt*om-mu)**2/np.where(den>0,den,1),0)
    return float(e[int(np.argmax(vb))])

def stats_all(d):
    """d: paired differences (new - base)"""
    d=np.asarray(d,float); n=len(d)
    _,tp=stats.ttest_1samp(d,0.0)
    try: _,wp=stats.wilcoxon(d,alternative="two-sided")
    except Exception: wp=1.0
    rng=np.random.RandomState(0); boot=np.array([d[rng.randint(0,n,n)].mean() for _ in range(BOOT_N)])
    ci=[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))]
    signs=np.array(list(itertools.product([-1,1],repeat=n)),dtype=np.int8)
    pex=float((np.abs((signs*d).mean(axis=1))>=abs(d.mean())-1e-12).mean())
    return {"mean_diff":round(float(d.mean()),4),"t_p":float(tp),"w_p":float(wp),
            "ci95":[round(ci[0],4),round(ci[1],4)],"p_exact":round(pex,7),
            "n_pos":int((d>0).sum()),"n":n,
            "sig_bonf":bool(tp<ALPHA_BONF and wp<ALPHA_BONF and ci[0]>0)}


def main():
    ud=pd.read_csv(os.path.join(DATA,"ukdale_house1_agg+appliances_6s.csv"))
    ud["datetime"]=pd.to_datetime(ud["datetime"]); ud=ud.sort_values("datetime").reset_index(drop=True)
    dt=ud["datetime"].values; n=len(ud); pp=W//2; hi=n-pp-1
    ns=int((pd.Series(dt)<SRC_END).sum()); ng=int(((pd.Series(dt)>=SRC_END)&(pd.Series(dt)<TGT_START)).sum())
    idx_src=np.arange(pp,min(hi,ns-pp-1),10)
    sel=np.random.RandomState(0).choice(len(idx_src),5000,replace=False); sel.sort(); idx_src=idx_src[sel]
    idx_tgt=np.arange(ns+ng+pp,hi,60); nc=max(10,int(0.2*len(idx_tgt)))
    idx_cal,idx_test=idx_tgt[:nc],idx_tgt[nc:]; idx_non=np.arange(ns+ng+pp,hi,W)
    agg=ud["aggregate"].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
    print(f"src={len(idx_src)} cal={len(idx_cal)} test={len(idx_test)} non={len(idx_non)}",flush=True)
    report={"purpose":"V9 fully unified statistics (single source for all tables)",
            "protocol":{"PI_STAR":PI_STAR,"Q_STAR":Q_STAR,"PI_SPARSE":PI_SPARSE,"seeds":SEEDS,
                        "bonf_alpha":ALPHA_BONF,"boot_n":BOOT_N,
                        "oracle":"101 quantiles of test predictions with test labels; upper bound only",
                        "source":"UK-DALE house1 real aggregate"},
            "apps":{}}
    for app,col in APPS:
        y=ud[col].interpolate(limit_direction="both").bfill().ffill().values.astype(np.float64)
        ys=y[idx_src]; nv=int(0.15*len(ys))
        Xs=mw(agg,idx_src); Xtr,Xv=Xs[:-nv],Xs[-nv:]; ytr,yv=ys[:-nv],ys[-nv:]
        Xca=mw(agg,idx_cal); Xte=mw(agg,idx_test); Xn=mw(agg,idx_non)
        yb=(y[idx_test]>10).astype(int); ybn=(y[idx_non]>10).astype(int)
        pi=float((ytr>10).mean()); alpha=1.0 if pi>=PI_STAR else 0.0
        rec={"pi_s":round(pi,4),"alpha":alpha,"test_pos":int(yb.sum()),"non_pos":int(ybn.sum()),
             "P1":[],"P2":[],"P3":[],"P4":[],"Otsu":[],"P1n":[],"P2n":[]}
        for seed in SEEDS:
            m0=train(Net(0.0),Xtr,ytr,Xv,yv,seed)
            s0c=predict(m0,Xca); s0t=predict(m0,Xte); s0n=predict(m0,Xn)
            t1=tau_gmm(s0c,pi); rec["P1"].append(round(f1(yb,(s0t>t1).astype(int)),4))
            rec["P1n"].append(round(f1(ybn,(s0n>t1).astype(int)),4))
            rec["P3"].append(round(f1(yb,(s0t>selftrain(s0c,s0t)).astype(int)),4))
            if alpha==1.0:
                m1=train(Net(1.0),Xtr,ytr,Xv,yv,seed)
                s1c=predict(m1,Xca); s1t=predict(m1,Xte); s1n=predict(m1,Xn)
            else: s1c,s1t,s1n=s0c,s0t,s0n
            # Otsu 基线挂载在规则选择的表示上(与 V8/手稿 Table 2 口径一致):
            # alpha=0 时 s1t=s0t,s1c=s0c; alpha=1 时为归一化表示。
            rec["Otsu"].append(round(f1(yb,(s1t>otsu(s1c)).astype(int)),4))
            t2=float(np.percentile(s1t,Q_STAR*100)) if pi<PI_SPARSE else tau_gmm(s1c,pi)
            rec["P2"].append(round(f1(yb,(s1t>t2).astype(int)),4))
            rec["P2n"].append(round(f1(ybn,(s1n>t2).astype(int)),4))
            qs=np.unique(np.percentile(s1t,np.linspace(0,100,101)))
            rec["P4"].append(round(max(f1(yb,(s1t>t).astype(int)) for t in qs),4))
        p1=np.array(rec["P1"]); p2=np.array(rec["P2"]); p3=np.array(rec["P3"])
        rec["mean"]={k:round(float(np.mean(rec[k])),4) for k in ["P1","P2","P3","P4","Otsu","P1n","P2n"]}
        rec["std"]={k:round(float(np.std(rec[k],ddof=1)),4) for k in ["P1","P2","P3","P4"]}
        rec["stats_P2_P1"]=stats_all(p2-p1)
        rec["stats_P2_P3"]=stats_all(p2-p3)
        rec["nonoverlap_diff"]={"mean":round(float(np.mean(np.array(rec["P2n"])-np.array(rec["P1n"]))),4),
                                "n_pos":int((np.array(rec["P2n"])>np.array(rec["P1n"])).sum()),
                                "n_zero":int((np.array(rec["P2n"])==np.array(rec["P1n"])).sum())}
        report["apps"][app]=rec
        print(f"[{app}] pi={pi:.4f} P1={rec['mean']['P1']}±{rec['std']['P1']} P2={rec['mean']['P2']}±{rec['std']['P2']} "
              f"P3={rec['mean']['P3']} P4={rec['mean']['P4']}±{rec['std']['P4']} Otsu={rec['mean']['Otsu']} "
              f"non={rec['nonoverlap_diff']} stat={rec['stats_P2_P1']}",flush=True)
    npass=sum(1 for a,r in report["apps"].items() if r["stats_P2_P1"]["sig_bonf"] and r["nonoverlap_diff"]["mean"]>=0)
    report["verdict"]={"n_apps_pass":npass,"gate":bool(npass>=2)}
    with open(os.path.join(OUT,"v9_unified_all.json"),"w",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(f"\nVERDICT pass={npass}/3",flush=True)

if __name__=="__main__": main()
