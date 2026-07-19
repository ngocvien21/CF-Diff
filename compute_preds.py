import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch, scipy.sparse as sp, cfdiffc
torch.set_num_threads(4)
def csr(a,nu,ni): return sp.csr_matrix((np.ones(len(a)),(a[:,0],a[:,1])),shape=(nu,ni),dtype=np.float64)
tr=np.load("datasets/train_list_ML-1M.npy",allow_pickle=True)
nu=5949; ni=2810
Rtr=csr(tr,nu,ni); sec=torch.load("datasets/sec_hop_inters_ML_1M.pt"); X=torch.FloatTensor(Rtr.toarray())
C=cfdiffc.build_content_features(Rtr.tocsr().astype(np.float32),dim=64,seed=1)
P=cfdiffc.build_user_profiles(Rtr.tocsr().astype(np.float32),C)
Pn=torch.nn.functional.normalize(torch.tensor(P),dim=1); Cn=torch.nn.functional.normalize(torch.tensor(C),dim=1)
SIM=(Pn@Cn.t()).float()
diff=cfdiffc.ICPDiffusion(0.1,0.1,0.2,5,"cpu"); bs=256
def preds(model,use_mu):
    mu_full=torch.softmax(10.0*SIM,dim=1) if use_mu else None
    out=[]
    with torch.no_grad():
        for s in range(0,nu,bs):
            mu=None if mu_full is None else mu_full[s:s+bs]
            out.append(diff.p_sample(model,X[s:s+bs],sec[s:s+bs],5,mu=mu))
    return torch.cat(out,0)
mb=cfdiffc.CAM_AE(16,2,2,ni,10,dim_inters=128); mb.load_state_dict(torch.load("runs4/baseline.pt")["best_state"]); mb.eval()
ml=cfdiffc.CAM_AE(16,2,2,ni,10,dim_inters=128); ml.load_state_dict(torch.load("runs4/icp_lc.pt")["best_state"]); ml.eval()
torch.save({"pred_b":preds(mb,False),"pred_l":preds(ml,True),"SIM":SIM}, "/tmp/preds.pt")
print("saved preds")
