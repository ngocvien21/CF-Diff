import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, torch, scipy.sparse as sp, math
import evaluate_utils
torch.set_num_threads(4)
def csr(a,nu,ni): return sp.csr_matrix((np.ones(len(a)),(a[:,0],a[:,1])),shape=(nu,ni),dtype=np.float64)
nu,ni=5949,2810
tr=np.load("datasets/train_list_ML-1M.npy",allow_pickle=True)
va=np.load("datasets/valid_list_ML-1M.npy",allow_pickle=True)
te=np.load("datasets/test_list_ML-1M.npy",allow_pickle=True)
Rtr=csr(tr,nu,ni); Rva=csr(va,nu,ni); Rte=csr(te,nu,ni)
deg=np.asarray(Rtr.sum(0)).ravel(); cold=set(np.where(deg<20)[0].tolist()); warm_idx=np.where(deg>=20)[0]
warm_mask=torch.zeros(ni,dtype=torch.bool); warm_mask[warm_idx]=True
gav=[Rva[i].nonzero()[1].tolist() for i in range(nu)]; gcv=[[i for i in g if i in cold] for g in gav]
gat=[Rte[i].nonzero()[1].tolist() for i in range(nu)]; gct=[[i for i in g if i in cold] for g in gat]
ucv=[i for i in range(nu) if gcv[i]]; uct=[i for i in range(nu) if gct[i]]
maskv=Rtr; maskt=(Rtr+Rva)
d=torch.load("/tmp/preds.pt"); pred_b=d["pred_b"]; pred_l=d["pred_l"]; SIM=d["SIM"]
setv=[set(g) for g in gav]; sett=[set(g) for g in gat]
topN=[10,20,50,100]

def fast_rn20(sc, mask, cold_only):
    sc=sc.clone()
    if cold_only: sc[:,warm_mask]=-np.inf
    sc[mask.nonzero()]=-1e9
    _,ii=torch.topk(sc,20); ii=ii.numpy()
    if cold_only: users=ucv; GT=gcv
    else: users=list(range(nu)); GT=gav
    R=N=0.0
    for u in users:
        gt=set(GT[u])
        if not gt: continue
        hit=0; dcg=0.0
        for r,it in enumerate(ii[u]):
            if it in gt: hit+=1; dcg+=1.0/math.log2(r+2)
        idcg=sum(1.0/math.log2(r+2) for r in range(min(len(gt),20)))
        R+=hit/len(gt); N+=dcg/idcg
    return R/len(users), N/len(users)

def full_test(sc, cold_only):
    sc=sc.clone()
    if cold_only: sc[:,warm_mask]=-np.inf
    sc[maskt.nonzero()]=-1e9
    _,ii=torch.topk(sc,100)
    if cold_only: PL=[ii[u].tolist() for u in uct]; GT=[gct[u] for u in uct]
    else: PL=ii.tolist(); GT=gat
    r=evaluate_utils.computeTopNAccuracy(GT,PL,topN)
    return {"recall":r[1],"ndcg":r[2],"precision":r[0]}

def full_val_rn20(sc):
    ov=fast_rn20(sc,maskv,False); co=fast_rn20(sc,maskv,True); return ov,co

base_ov=fast_rn20(pred_b,maskv,False)[0]
print("baseline val overall R@20:",round(base_ov,4))
def select(pred0):
    best=None
    for tau in (6,10,15):
        mu=torch.softmax(tau*SIM,dim=1)
        for beta in (2.,4.,6.,8.,12.):
            sc=pred0+beta*mu
            ov=fast_rn20(sc,maskv,False)[0]; cn=fast_rn20(sc,maskv,True)[1]
            if ov>=0.995*base_ov and (best is None or cn>best[0]): best=(cn,tau,beta)
    return best[1],best[2]

res={}
res["CF-Diff"]={"overall_test":full_test(pred_b,False),"cold_test":full_test(pred_b,True),
                "val":{"overall_r20":round(fast_rn20(pred_b,maskv,False)[0],4),"overall_n20":round(fast_rn20(pred_b,maskv,False)[1],4),
                       "cold_r20":round(fast_rn20(pred_b,maskv,True)[0],4),"cold_n20":round(fast_rn20(pred_b,maskv,True)[1],4)}}
for name,pred0 in [("CF-Diff-C (ICP)",pred_b),("CF-Diff-C (ICP+L_content)",pred_l)]:
    tau,beta=select(pred0); mu=torch.softmax(tau*SIM,dim=1); sc=pred0+beta*mu
    res[name]={"sel":{"tau":tau,"beta":beta},"overall_test":full_test(sc,False),"cold_test":full_test(sc,True),
               "val":{"overall_r20":round(fast_rn20(sc,maskv,False)[0],4),"cold_r20":round(fast_rn20(sc,maskv,True)[0],4),
                      "cold_n20":round(fast_rn20(sc,maskv,True)[1],4)}}
    print(name,"tau,beta=",tau,beta)
json.dump(res,open("runs4/final_results.json","w"),indent=1)
print("\n=== TEST (R@20 / N@20) ===")
for k,v in res.items():
    o=v["overall_test"]; c=v["cold_test"]
    print(f"{k:28} overall R@20={o['recall'][1]:.4f} N@20={o['ndcg'][1]:.4f} | cold R@20={c['recall'][1]:.4f} N@20={c['ndcg'][1]:.4f}")
