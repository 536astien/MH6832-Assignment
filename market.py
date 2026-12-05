"""Shared finite MDP; amounts are dollars, returns are weekly."""
import numpy as np
from itertools import product
from pathlib import Path
L, X0, H = 40, 60, 80
GRID = np.arange(L,H,2)
M = len(GRID)
START = int(np.where(GRID==X0)[0][0])
ALPHA, GAMMA = .025, .95
P_UP = .48 + .015*np.arange(10)
UP = .12 + .008*np.arange(10)
DOWN = -.10 - .006*np.arange(10)
D = np.array([[2]*10,[4]*10,[6]*10,[0]*5+[8]*5,[0]*5+[12]*5],float)
NAMES = ['A','B','C','D','E']
FEAS = D.sum(axis=1)[None,:] <= GRID[:,None]
OUT = Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)

def model():
    bits = np.array(list(product([False,True],repeat=10)))
    z = np.where(bits,UP,DOWN)
    prob = np.prod(np.where(bits,P_UP,1-P_UP),axis=1)
    P = np.zeros((M,len(D),M)); R = np.zeros((M,len(D)))
    for s,x in enumerate(GRID):
        for a in np.flatnonzero(FEAS[s]):
            y = x+np.round(z@D[a], 10)
            R[s,a] = prob@(-np.expm1(-ALPHA*y))
            idx = np.searchsorted(GRID,y,side='right')-1
            ok = (y>=L)&(y<H)
            P[s,a] = np.bincount(idx[ok],weights=prob[ok],minlength=M)
    return R,P

def qvalues(v,R,P):
    return np.where(FEAS,R+GAMMA*(P@v),-np.inf)

def policy_probs(g,eps=0):
    pi=eps*FEAS/FEAS.sum(axis=1,keepdims=True)
    pi[np.arange(M),g]+=1-eps
    return pi

def evaluate(g,R,P,eps=0):
    pi=policy_probs(g,eps)
    return np.linalg.solve(np.eye(M)-GAMMA*np.einsum('sa,sat->st',pi,P),np.sum(pi*R,axis=1))

def initial():
    return np.argmax(FEAS,axis=1)

def greedy(q):
    return np.argmax(np.where(FEAS,q,-np.inf),axis=1)

def moments():
    mu=P_UP*UP+(1-P_UP)*DOWN
    var=P_UP*(1-P_UP)*(UP-DOWN)**2
    return D@mu,(D**2)@var
