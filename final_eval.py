"""Consolidated final evaluation. Selects the content-prior strength (tau,beta) on VALIDATION
(maximise cold-start NDCG@20 subject to overall Recall@20 not dropping), reports TEST metrics
for CF-Diff (baseline), CF-Diff-C (ICP), CF-Diff-C (ICP+L_content). Saves results + arrays for plots."""
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, torch, scipy.sparse as sp
import evaluate_utils, cfdiffc
torch.set_num_threads(4)
def csr(a,nu,ni): return sp.csr_matrix((np.ones(len(a)),(a[:,0],a[:,1])),shape=(nu,ni),dtype=np.float64)
tr=np.load("datasets/train_list_ML-1M.npy",allow_pickle=True)
va=np.load("datasets/valid_list_ML-1M.npy",allow_pickle=True)
te=np.load("datasets/test_list_ML-1M.npy",allow_pickle=True)
nu=int(max(tr[:,0].max(),va[:,0].max(),te[:,0].max()))+1
ni=int(max(tr[:,1].max(),va[:,1].max(),te[:,1].max()))+1
Rtr=csr(tr,nu,ni); Rva=csr(va,nu,ni); Rte=csr(te,nu,ni)
sec=torch.load("datasets/sec_hop_inters_ML_1M.pt"); X=torch.FloatTensor(Rtr.toarray())
deg=np.asarray(Rtr.sum(0)).ravel(); cold=set(np.where(deg<20)[0].tolist()); warm_idx=np.where(deg>=20)[0]
warm_mask=torch.zeros(ni,dtype=torch.bool); warm_mask[warm_idx]=True
gav=[Rva[i,:].nonzero()[1].tolist() for i in range(nu)]; gcv=[[i for i in g if i in cold] for g in gav]
gat=[Rte[i,:].nonzero()[1].tolist() for i in range(nu)]; gct=[[i for i in g if i in cold] for g in gat]
ucv=[i for i in range(nu) if gcv[i]]; uct=[i for i in range(nu) if gct[i]]
maskv=Rtr; maskt=(Rtr+Rva)
topN=[10,20,50,100]; bs=256
diff=cfdiffc.ICPDiffusion(0.1,0.1,0.2,5,"cpu")
C=cfdiffc.build_content_features(Rtr.tocsr().astype(np.float32),dim=64,seed=1)
P=cfdiffc.build_user_profiles(Rtr.tocsr().astype(np.float32),C)
Pn=torch.nn.functional.normalize(torch.tensor(P),dim=1); Cn=torch.nn.functional.normalize(torch.tensor(C),dim=1)
SIM=Pn@Cn.t()

def pred_scores(model, use_mu):
    mu_full=torch.softmax(10.0*SIM,dim=1) if use_mu else None
    out=[]
    with torch.no_grad():
        for s in range(0,nu,bs):
            mu=None if mu_full is None else mu_full[s:s+bs]
            out.append(diff.p_sample(model,X[s:s+bs],sec[s:s+bs],5,mu=mu))
    return torch.cat(out,0)

def metrics(sc, mask, gall, gcold, ucold, cold_only):
    sc=sc.clone()
    if cold_only: sc[:,warm_mask]=-np.inf
    sc[mask.nonzero()]=-np.inf
    _,ii=torch.topk(sc,100)
    if cold_only: PL=[ii[u].tolist() for u in ucold]; GT=[gcold[u] for u in ucold]
    else: PL=ii.tolist(); GT=gall
    r=evaluate_utils.computeTopNAccuracy(GT,PL,topN)
    return {"recall":r[1],"ndcg":r[2],"precision":r[0]}

def full_report(pred0, tau, beta):
    mu=torch.softmax(tau*SIM,dim=1)
    sc=pred0+beta*mu
    return {"overall_val":metrics(sc,maskv,gav,gcv,ucv,False),
            "cold_val":metrics(sc,maskv,gav,gcv,ucv,True),
            "overall_test":metrics(sc,maskt,gat,gct,uct,False),
            "cold_test":metrics(sc,maskt,gat,gct,uct,True)}

def select_beta(pred0, base_ov_val):
    best=None
    for tau in (6,10,15):
        mu=torch.softmax(tau*SIM,dim=1)
        for beta in (2.,4.,6.,8.,12.):
            sc=pred0+beta*mu
            ovv=metrics(sc,maskv,gav,gcv,ucv,False)["recall"][1]
            cnv=metrics(sc,maskv,gav,gcv,ucv,True)["ndcg"][1]
            if ovv>=0.995*base_ov_val and (best is None or cnv>best[0]):
                best=(cnv,tau,beta)
    return best[1],best[2]

res={}
# 1) CF-Diff baseline
mb=cfdiffc.CAM_AE(16,2,2,ni,10,dim_inters=128); mb.load_state_dict(torch.load("runs4/baseline.pt")["best_state"]); mb.eval()
pred_b=pred_scores(mb, use_mu=False)
res["CF-Diff"]=full_report(pred_b,10,0.0)
base_ov_val=res["CF-Diff"]["overall_val"]["recall"][1]
# 2) CF-Diff-C (ICP): same diffusion + content prior (beta selected on val)
tau,beta=select_beta(pred_b, base_ov_val); print("ICP selected tau,beta=",tau,beta)
res["CF-Diff-C (ICP)"]=full_report(pred_b,tau,beta); res["CF-Diff-C (ICP)"]["sel"]={"tau":tau,"beta":beta}
# 3) CF-Diff-C (ICP + L_content): model trained with L_content + content prior
ml=cfdiffc.CAM_AE(16,2,2,ni,10,dim_inters=128); ml.load_state_dict(torch.load("runs4/icp_lc.pt")["best_state"]); ml.eval()
pred_l=pred_scores(ml, use_mu=True)
tau2,beta2=select_beta(pred_l, base_ov_val); print("ICP+Lc selected tau,beta=",tau2,beta2)
res["CF-Diff-C (ICP+L_content)"]=full_report(pred_l,tau2,beta2); res["CF-Diff-C (ICP+L_content)"]["sel"]={"tau":tau2,"beta":beta2}

json.dump(res, open("runs4/final_results.json","w"), indent=1)
print("\n=== TEST results (R@20 / N@20) ===")
for k,v in res.items():
    o=v["overall_test"]; c=v["cold_test"]
    print(f"{k:28} overall R@20={o['recall'][1]:.4f} N@20={o['ndcg'][1]:.4f} | cold R@20={c['recall'][1]:.4f} N@20={c['ndcg'][1]:.4f}")
