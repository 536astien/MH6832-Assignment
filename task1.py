"""Synchronous value iteration."""
from market import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
ETA=1e-10

def solve(R,P):
    v=np.zeros(M); trace=[float(v[START])]
    while True:
        new=qvalues(v,R,P).max(axis=1)
        delta=np.max(abs(new-v)); v=new; trace.append(float(v[START]))
        if delta<=ETA: break
    return v,greedy(qvalues(v,R,P)),trace

def main():
    v,g,trace=solve(*model())
    fig,ax=plt.subplots(figsize=(5.6,1.65)); ax.plot(trace,lw=1.7); ax.set(xlabel='Sweep k',ylabel='Value at x0'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/'value_iteration.pdf'); plt.close(fig)
    result=dict(value=float(v[START]),portfolio=NAMES[g[START]],sweeps=len(trace)-1)
    (OUT/'task1.json').write_text(json.dumps(result,indent=2)); print(result)
if __name__=='__main__': main()
