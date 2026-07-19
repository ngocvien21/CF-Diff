"""
CF-Diff-C reduced-scale trainer with checkpoint/resume (CPU, 45s-call friendly).
Modes: baseline (N(0,I) prior) | icp (Informative Content Prior) | icp_lc (ICP + L_content).
Trains both configs identically; only the diffusion prior differs.
Run repeatedly; it resumes from ckpt and stops when target epochs reached.
"""
import warnings; warnings.filterwarnings("ignore")
import argparse, json, os, time, math
import numpy as np, torch, scipy.sparse as sp
import data_utils, evaluate_utils, cfdiffc

def load_all(dp="datasets/"):
    tr=np.load(dp+"train_list_ML-1M.npy",allow_pickle=True)
    va=np.load(dp+"valid_list_ML-1M.npy",allow_pickle=True)
    te=np.load(dp+"test_list_ML-1M.npy",allow_pickle=True)
    n_user=int(max(tr[:,0].max(),va[:,0].max(),te[:,0].max()))+1
    n_item=int(max(tr[:,1].max(),va[:,1].max(),te[:,1].max()))+1
    def csr(a): return sp.csr_matrix((np.ones(len(a)),(a[:,0],a[:,1])),shape=(n_user,n_item),dtype=np.float64)
    return csr(tr),csr(va),csr(te),n_user,n_item

def gt_lists(csr_m,n_user):
    return [csr_m[i,:].nonzero()[1].tolist() for i in range(n_user)]

def evaluate(model,diff,X,sec,mask,gt_all,gt_cold,uc,warm_mask,topN,mu_full,bs,steps):
    """overall = full-ranking over all items; cold = ranking among COLD items only
       (warm items masked), averaged over users who have >=1 cold ground-truth item."""
    model.eval(); n=X.shape[0]
    S=[]
    with torch.no_grad():
        for s in range(0,n,bs):
            mu=None if mu_full is None else mu_full[s:s+bs]
            p=diff.p_sample(model,X[s:s+bs],sec[s:s+bs],steps,mu=mu)
            p[mask[s:s+p.shape[0]].nonzero()]=-np.inf
            S.append(p)
    S=torch.cat(S,0)
    _,ii=torch.topk(S,topN[-1]); pred=ii.cpu().numpy().tolist()
    overall=evaluate_utils.computeTopNAccuracy(gt_all,pred,topN)
    Sc=S.clone(); Sc[:,warm_mask]=-np.inf
    _,iic=torch.topk(Sc,topN[-1])
    PLc=[iic[u].cpu().numpy().tolist() for u in uc]; GTc=[gt_cold[u] for u in uc]
    cold=evaluate_utils.computeTopNAccuracy(GTc,PLc,topN)
    return overall,cold

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",required=True,choices=["baseline","icp","icp_lc"])
    ap.add_argument("--epochs",type=int,default=60)
    ap.add_argument("--max_seconds",type=float,default=32.0)
    ap.add_argument("--bs",type=int,default=256)
    ap.add_argument("--lr",type=float,default=1e-3)
    ap.add_argument("--dim_inters",type=int,default=128)
    ap.add_argument("--steps",type=int,default=5)
    ap.add_argument("--noise_scale",type=float,default=0.1)
    ap.add_argument("--noise_min",type=float,default=0.1)
    ap.add_argument("--noise_max",type=float,default=0.2)
    ap.add_argument("--tau",type=float,default=15.0)
    ap.add_argument("--prior_scale",type=float,default=40.0)
    ap.add_argument("--lam",type=float,default=0.05)
    ap.add_argument("--cold_thr",type=int,default=20)
    ap.add_argument("--eval_every",type=int,default=5)
    ap.add_argument("--seed",type=int,default=1)
    ap.add_argument("--ckpt",default="runs/{mode}.pt")
    ap.add_argument("--log",default="runs/{mode}.json")
    a=ap.parse_args()
    ck=a.ckpt.format(mode=a.mode); lg=a.log.format(mode=a.mode)
    os.makedirs(os.path.dirname(ck),exist_ok=True)
    torch.set_num_threads(4)
    t0=time.time()

    tr,va,te,n_user,n_item=load_all()
    X=torch.FloatTensor(tr.toarray())
    sec=torch.load("datasets/sec_hop_inters_ML_1M.pt")
    deg=np.asarray(tr.sum(0)).ravel()
    cold_set=set(np.where(deg<a.cold_thr)[0].tolist())
    warm_mask=torch.zeros(n_item,dtype=torch.bool); warm_mask[np.where(deg>=a.cold_thr)[0]]=True
    mask_val=tr; mask_test=(tr+va)
    ga=gt_lists(va,n_user); gc=[[i for i in g if i in cold_set] for g in ga]
    ga_t=gt_lists(te,n_user); gc_t=[[i for i in g if i in cold_set] for g in ga_t]
    uc=[i for i in range(n_user) if gc[i]]      # val users with >=1 cold item
    uc_t=[i for i in range(n_user) if gc_t[i]]  # test users with >=1 cold item
    print(f"cold items={len(cold_set)} ({100*len(cold_set)/n_item:.1f}%) | val cold-users={len(uc)} test cold-users={len(uc_t)}")

    # content prior + (for L_content) per-user content-similarity target on cold items
    mu_full=None; content_target=None; cold_mask=None
    if a.mode in ("icp","icp_lc"):
        C=cfdiffc.build_content_features(tr.tocsr().astype(np.float32),dim=64,seed=a.seed)
        P=cfdiffc.build_user_profiles(tr.tocsr().astype(np.float32),C)
        Ct=torch.tensor(C); Pt=torch.tensor(P)
        mu_full=cfdiffc.content_prior_batch(Pt,Ct,tau=a.tau)                 # softmax prior (sums to 1)
        if a.mode=="icp_lc":
            Pn=torch.nn.functional.normalize(Pt,dim=1); Cn=torch.nn.functional.normalize(Ct,dim=1)
            content_target=((Pn@Cn.t())+1.0)/2.0                            # cos->[0,1]  (n_user,n_item)
            cold_mask=torch.tensor([1 if i in cold_set else 0 for i in range(n_item)],dtype=torch.bool)

    topN=[10,20,50,100]
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    diff=cfdiffc.ICPDiffusion(a.noise_scale,a.noise_min,a.noise_max,a.steps,"cpu")
    model=cfdiffc.CAM_AE(16,2,2,n_item,10,dim_inters=a.dim_inters)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)

    start_epoch=1; best={"val_sel":-1}; hist=[]; best_state=None
    if os.path.exists(ck):
        st=torch.load(ck)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        diff.Lt_history=st["Lt_history"]; diff.Lt_count=st["Lt_count"]
        start_epoch=st["epoch"]+1; best=st["best"]; hist=st["hist"]; best_state=st.get("best_state")
        torch.set_rng_state(st["rng"])
        print(f"[resume] {a.mode} from epoch {start_epoch}")

    lam=a.lam if a.mode=="icp_lc" else 0.0
    def save():
        torch.save({"model":model.state_dict(),"opt":opt.state_dict(),"epoch":epoch,
                    "Lt_history":diff.Lt_history,"Lt_count":diff.Lt_count,
                    "best":best,"best_state":best_state,"hist":hist,
                    "rng":torch.get_rng_state(),"args":vars(a)},ck)
        json.dump({"mode":a.mode,"args":vars(a),"hist":hist,"best":best},open(lg,"w"),indent=1)

    for epoch in range(start_epoch,a.epochs+1):
        model.train(); tot=0.0
        for s in range(0,n_user,a.bs):
            b=X[s:s+a.bs]; b2=sec[s:s+a.bs]
            mu=None if mu_full is None else mu_full[s:s+a.bs]
            ct=None if content_target is None else content_target[s:s+a.bs]
            opt.zero_grad()
            out=diff.training_losses(model,b,b2,mu=mu,reweight=True,lam=lam,content_target=ct,cold_mask=cold_mask)
            loss=out["loss"].mean(); loss.backward(); opt.step(); tot+=float(loss)
        rec={"epoch":epoch,"loss":round(tot,3)}
        if epoch%a.eval_every==0 or epoch==a.epochs:
            ov,co=evaluate(model,diff,X,sec,mask_val,ga,gc,uc,warm_mask,topN,mu_full,a.bs,a.steps)  # validation only
            rec.update({"val_overall_r20":ov[1][1],"val_overall_n20":ov[2][1],
                        "val_cold_r20":co[1][1],"val_cold_n20":co[2][1]})
            if ov[1][1]>best["val_sel"]:   # model selection by overall Recall@20 (paper protocol)
                best={"epoch":epoch,"val_sel":ov[1][1],
                      "val_overall":{"recall":ov[1],"ndcg":ov[2]},
                      "val_cold":{"recall":co[1],"ndcg":co[2]}}
                best_state={k:v.clone() for k,v in model.state_dict().items()}
            print(f"[{a.mode}] ep{epoch} loss{tot:.2f} val_ov_R20={ov[1][1]:.4f} val_cold_R20={co[1][1]:.4f} N20={co[2][1]:.4f}")
        hist.append(rec); save()
        if time.time()-t0>a.max_seconds and epoch<a.epochs:
            print(f"[pause] {a.mode} at epoch {epoch}/{a.epochs} ({time.time()-t0:.0f}s)"); return
    # final: restore best-by-val model and evaluate on TEST once
    if best_state is not None: model.load_state_dict(best_state)
    ovt,cot=evaluate(model,diff,X,sec,mask_test,ga_t,gc_t,uc_t,warm_mask,topN,mu_full,a.bs,a.steps)
    best["test_overall"]={"recall":ovt[1],"ndcg":ovt[2],"precision":ovt[0]}
    best["test_cold"]={"recall":cot[1],"ndcg":cot[2],"precision":cot[0]}
    save()
    print(f"[done] {a.mode} best ep{best.get('epoch')} TEST cold R@20={cot[1][1]:.4f} N@20={cot[2][1]:.4f} | overall R@20={ovt[1][1]:.4f} N@20={ovt[2][1]:.4f}")

if __name__=="__main__":
    main()
