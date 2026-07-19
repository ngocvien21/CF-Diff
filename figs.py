import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.sparse as sp
plt.rcParams.update({"font.size":12,"axes.grid":True,"grid.alpha":.3,"figure.dpi":130,"axes.axisbelow":True})
OUT="paper_assets/figs"; os.makedirs(OUT,exist_ok=True)
C1,C2,C3="#4C72B0","#DD8452","#55A868"   # baseline, ICP, ICP+Lc

# ---- data ----
r=json.load(open("runs4/final_results.json"))
names=["CF-Diff","CF-Diff-C (ICP)","CF-Diff-C (ICP+L_content)"]
short=["CF-Diff\n(baseline)","CF-Diff-C\n(ICP)","CF-Diff-C\n(ICP+L_content)"]
cols=[C1,C2,C3]

# Fig 1: item interaction distribution
tr=np.load("datasets/train_list_ML-1M.npy",allow_pickle=True)
ni=2810; deg=np.asarray(sp.csr_matrix((np.ones(len(tr)),(tr[:,0],tr[:,1])),shape=(5949,ni)).sum(0)).ravel()
fig,ax=plt.subplots(figsize=(6.6,4))
bins=[0,10,20,50,100,200,500,deg.max()+1]
labels=["<10","10-20","20-50","50-100","100-200","200-500","500+"]
cnt=[int(((deg>=bins[i])&(deg<bins[i+1])).sum()) for i in range(len(bins)-1)]
barcol=["#C44E52","#C44E52"]+["#4C72B0"]*5
b=ax.bar(labels,cnt,color=barcol,edgecolor="white")
ax.set_xlabel("So luot tuong tac cua item (train)"); ax.set_ylabel("So luong item")
ncold=int((deg<20).sum())
ax.set_title(f"Phan bo item theo do pho bien — cold-start (<20): {ncold} item ({100*ncold/ni:.1f}%)")
ax.bar_label(b,fontsize=9)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#C44E52",label="Cold-start (<20)"),Patch(color="#4C72B0",label="Warm (>=20)")])
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_item_distribution.png"); plt.close()

# Fig 2: training loss curves
fig,ax=plt.subplots(figsize=(6.6,4))
for mode,c,lab in [("baseline",C1,"CF-Diff (baseline)"),("icp_lc",C3,"CF-Diff-C (ICP+L_content)")]:
    h=json.load(open(f"runs4/{mode}.json"))["hist"]
    e=[x["epoch"] for x in h]; l=[x["loss"] for x in h]
    ax.plot(e,l,marker="o",ms=3,color=c,label=lab)
ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss"); ax.set_title("Duong cong huan luyen tren ML-1M")
ax.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/fig2_training_loss.png"); plt.close()

# Fig 3: cold-start test metrics grouped bars (R@10,R@20,N@10,N@20)
K=[10,20,50,100]
def get(name,grp,metric,k): return r[name][grp][metric][K.index(k)]
mets=[("R@10","recall",10),("R@20","recall",20),("N@10","ndcg",10),("N@20","ndcg",20)]
x=np.arange(len(mets)); w=0.26
fig,ax=plt.subplots(figsize=(7.2,4.2))
for j,(nm,c) in enumerate(zip(names,cols)):
    vals=[get(nm,"cold_test",m,k) for _,m,k in mets]
    bb=ax.bar(x+(j-1)*w,vals,w,color=c,label=short[j].replace("\n"," "))
    ax.bar_label(bb,fmt="%.3f",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in mets])
ax.set_ylabel("Gia tri"); ax.set_title("Do do tren nhom COLD-START (test) — xep hang trong nhom cold")
ax.legend(fontsize=9); plt.tight_layout(); plt.savefig(f"{OUT}/fig3_coldstart_metrics.png"); plt.close()

# Fig 4: overall test metrics grouped bars
mets2=[("R@20","recall",20),("N@20","ndcg",20),("R@50","recall",50)]
x=np.arange(len(mets2))
fig,ax=plt.subplots(figsize=(7.2,4.2))
for j,(nm,c) in enumerate(zip(names,cols)):
    vals=[get(nm,"overall_test",m,k) for _,m,k in mets2]
    bb=ax.bar(x+(j-1)*w,vals,w,color=c,label=short[j].replace("\n"," "))
    ax.bar_label(bb,fmt="%.3f",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in mets2])
ax.set_ylabel("Gia tri"); ax.set_title("Do do TONG THE (test) — full ranking")
ax.legend(fontsize=9); plt.tight_layout(); plt.savefig(f"{OUT}/fig4_overall_metrics.png"); plt.close()

# Fig 5: relative improvement over baseline (cold-start)
fig,ax=plt.subplots(figsize=(7.0,4.2))
base={m:get("CF-Diff","cold_test",mm,k) for m,mm,k in mets}
impr={}
for nm,c in zip(names[1:],cols[1:]):
    vals=[100*(get(nm,"cold_test",mm,k)-base[m])/base[m] for m,mm,k in mets]
    impr[nm]=vals
xx=np.arange(len(mets)); w2=0.35
for j,nm in enumerate(names[1:]):
    bb=ax.bar(xx+(j-0.5)*w2,impr[nm],w2,color=cols[1+j],label=short[1+j].replace("\n"," "))
    ax.bar_label(bb,fmt="+%.1f%%",fontsize=8)
ax.axhline(0,color="k",lw=.8); ax.set_xticks(xx); ax.set_xticklabels([m[0] for m in mets])
ax.set_ylabel("Cai thien tuong doi (%)"); ax.set_title("Muc cai thien cold-start so voi CF-Diff (baseline)")
ax.legend(fontsize=9); plt.tight_layout(); plt.savefig(f"{OUT}/fig5_improvement.png"); plt.close()

# Fig 6: validation cold-start R@20 progression
fig,ax=plt.subplots(figsize=(6.6,4))
for mode,c,lab in [("baseline",C1,"CF-Diff (baseline)"),("icp_lc",C3,"CF-Diff-C (ICP+L_content)")]:
    h=json.load(open(f"runs4/{mode}.json"))["hist"]
    pts=[(x["epoch"],x["val_cold_r20"]) for x in h if "val_cold_r20" in x]
    ax.plot([p[0] for p in pts],[p[1] for p in pts],marker="s",color=c,label=lab)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation cold-start Recall@20")
ax.set_title("Tien trien Recall@20 nhom cold-start (validation)")
ax.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/fig6_val_progress.png"); plt.close()
print("figures saved to",OUT)
print(os.listdir(OUT))
