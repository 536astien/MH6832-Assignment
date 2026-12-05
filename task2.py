"""Exact policy evaluation and greedy improvement, preserving ties."""
from market import *
from task1 import solve as vi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
TIE=1e-12

def solve(R,P):
    g=initial(); policies=[]; trace=[]
    while True:
        v=evaluate(g,R,P); policies.append(g.copy()); trace.append(float(v[START]))
        q=qvalues(v,R,P); new=greedy(q)
        keep=q[np.arange(M),g]>=q.max(axis=1)-TIE
        new[keep]=g[keep]
        if np.array_equal(new,g): return v,g,trace,policies
        g=new

def main():
    R,P=model(); v,g,trace,policies=solve(R,P); vv,gg,_=vi(R,P)
    err=float(np.max(abs(v-vv))); assert err<1e-8
    fig,ax=plt.subplots(figsize=(5.6,1.65)); ax.plot(range(len(trace)),trace,marker='o'); ax.set(xlabel='Policy round j',ylabel='Value at x0',xticks=range(len(trace))); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/'policy_iteration.pdf'); plt.close(fig)
    rows=[[int(GRID[s]),NAMES[policies[0][s]],NAMES[policies[min(1,len(policies)-1)][s]],NAMES[g[s]]] for s in [0,START,M-1]]
    result=dict(value=float(v[START]),portfolio=NAMES[g[START]],error=err,policy_differences=int(np.sum(g!=gg)),rounds=len(trace)-1,table=rows,trace=trace)
    (OUT/'task2.json').write_text(json.dumps(result,indent=2)); print(result)
if __name__=='__main__': main()
