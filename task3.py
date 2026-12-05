"""First-visit Monte Carlo control with exact frozen-policy evaluation."""
from market import *
from task2 import solve as pi_solve
try:
    from numba import njit
except ImportError:  # fallback: same code in plain Python (slower, same results)
    def njit(f):
        return f
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
CHECKPOINTS=np.array([100,500,1000,3000,5000])
EPS=[0.,.05,.20]
SEEDS=[123,456,789]
TEST_N=2000

@njit
def episode(g,eps,es,pairs):
    s=START; first=-1
    if es:
        pair=pairs[np.random.randint(len(pairs))]; s=pair[0]; first=pair[1]
    states=[]; actions=[]; rewards=[]
    while True:
        a=g[s]
        if first>=0: a=first; first=-1
        elif eps>0 and np.random.random()<eps:
            feasible=np.flatnonzero(FEAS[s]); a=feasible[np.random.randint(len(feasible))]
        profit=0.
        for i in range(10):
            z=UP[i] if np.random.random()<P_UP[i] else DOWN[i]
            profit+=D[a,i]*z
        y=GRID[s]+np.round(profit,10)
        states.append(s); actions.append(a); rewards.append(-np.expm1(-ALPHA*y))
        if y<L: return states,actions,rewards,0
        if y>=H: return states,actions,rewards,1
        s=np.searchsorted(GRID,y,side='right')-1

@njit
def train(eps,es,seed,pairs):
    np.random.seed(seed)
    q=np.zeros((M,len(D))); count=np.zeros((M,len(D)),np.int64)
    g=np.zeros(M,np.int64); snapshots=np.empty((len(CHECKPOINTS),M),np.int64)
    cp=0
    for n in range(1,CHECKPOINTS[-1]+1):
        ss,aa,rr,_=episode(g,eps,es,pairs)
        returns=np.empty(len(ss)); ret=0.
        for t in range(len(ss)-1,-1,-1):
            ret=rr[t]+GAMMA*ret; returns[t]=ret
        seen=np.zeros((M,len(D)),np.bool_); visited=np.zeros(M,np.bool_)
        for t in range(len(ss)):
            s,a=ss[t],aa[t]; visited[s]=True
            if not seen[s,a]:
                seen[s,a]=True; count[s,a]+=1
                q[s,a]+=(returns[t]-q[s,a])/count[s,a]
        for s in range(M):
            if visited[s]:
                best=-np.inf
                for a in range(len(D)):
                    if FEAS[s,a] and q[s,a]>best: best=q[s,a]; g[s]=a
        if n==CHECKPOINTS[cp]:
            snapshots[cp]=g; cp+=1
            if cp==len(CHECKPOINTS): break
    return snapshots

@njit
def test(g,eps,seed,pairs,n):
    np.random.seed(seed); high=0; weeks=0
    for _ in range(n):
        ss,aa,rr,exit_type=episode(g,eps,False,pairs)
        high+=exit_type; weeks+=len(ss)
    return (n-high)/n,high/n,weeks/n

def main():
    R,P=model(); vstar,_,_,_=pi_solve(R,P); pairs=np.argwhere(FEAS)
    pilot=test(initial(),0.,101,pairs,1000)
    print('Pilot:',pilot,flush=True)
    runs=[]; tables=[]
    fig,ax=plt.subplots(figsize=(5.6,2.05))
    for i,(eps,seed) in enumerate(zip(EPS,SEEDS)):
        snaps=train(eps,i==0,seed,pairs)
        gaps=[float(vstar[START]-evaluate(g,R,P,eps)[START]) for g in snaps]
        assert min(gaps)>-1e-9
        label='Exploring starts' if i==0 else f'epsilon = {eps:.2f}'
        ax.plot(CHECKPOINTS,gaps,marker='o',ms=3,label=label)
        runs.append(dict(label=label,gaps=gaps,first=NAMES[snaps[0,START]],last=NAMES[snaps[-1,START]],final_policy=[NAMES[a] for a in snaps[-1]]))
        if i<2: tables.append(list(test(snaps[-1],eps,202+i,pairs,TEST_N)))
        print(runs[-1],flush=True)
    ax.set(xscale='log',xlabel='Training episodes (log scale)',ylabel='Optimality gap'); ax.grid(alpha=.2); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'exploration_sensitivity.pdf'); plt.close(fig)
    result=dict(checkpoints=CHECKPOINTS.tolist(),runs=runs,table=tables,pilot=list(pilot),test_n=TEST_N)
    (OUT/'task3.json').write_text(json.dumps(result,indent=2)); print(result,flush=True)
if __name__=='__main__': main()
