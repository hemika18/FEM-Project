"""
Here, we compute w(x), M(x), V(x), reactions and 
also do the plots for the beam.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from elem import hermite_shapes

OUT = Path("plots")
OUT.mkdir(exist_ok=True)

def evaluate_beam(model, d, points_per_element=300):
    X=[]; W=[]; M=[]; V=[]

    for e in range(model.nel):
        Le = model.le[e]
        de = d[model.LM[:, e]]
        x0 = model.x[model.CONNECT[0, e]-1]

        ss = np.linspace(0,1,points_per_element,
                         endpoint=(e == model.nel-1))

        for s in ss:
            N, B, B1 = hermite_shapes(s, Le)
            X.append(x0+s*Le)
            W.append(N @ de)
            M.append(-model.EI[e]*(B @ de))
            V.append(-model.EI[e]*(B1 @ de))

    return np.asarray(X), np.asarray(W), np.asarray(M), np.asarray(V)


def exact_w(x):
    z = np.minimum(x, 8-x)
    return 11*z*(z-4)**2*(z+2)/60480


def exact_M(x):
    z = np.minimum(x, 8-x)
    return 165*z - 55*z**2


def exact_V(x):
    x=np.asarray(x)
    V=np.empty_like(x,dtype=float)
    left=x<4
    right=x>4
    V[left]=165-110*x[left]
    V[right]=-165+110*(8-x[right])
    V[np.isclose(x,4)] = np.nan
    return V


def postprocessor(model, d, reactions):
    X,W,M,V = evaluate_beam(model,d)
    i = np.argmax(W)

    xx=np.linspace(0,8,1600)

    plt.figure(figsize=(8,5))
    plt.plot(X,1000*W,label="FEM")
    plt.plot(xx,1000*exact_w(xx),"--",label="Reference")
    plt.xlabel("x (m)")
    plt.ylabel("Deflection w (mm), downward positive")
    plt.title("Deflection Profile")
    plt.grid(True,alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(OUT/"deflection_profile.png",dpi=250); plt.close()

    plt.figure(figsize=(8,5))
    plt.plot(X,M,label="FEM")
    plt.plot(xx,exact_M(xx),"--",label="Reference")
    plt.xlabel("x (m)")
    plt.ylabel("Bending moment M (kN m)")
    plt.title("Bending Moment Diagram")
    plt.grid(True,alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(OUT/"bending_moment.png",dpi=250); plt.close()

    plt.figure(figsize=(8,5))
    plt.plot(X,V,label="FEM")
    left=xx<4; right=xx>4
    plt.plot(xx[left],exact_V(xx[left]),"--",label="Reference")
    plt.plot(xx[right],exact_V(xx[right]),"--")
    plt.axvline(4,linestyle=":")
    plt.xlabel("x (m)")
    plt.ylabel("Shear force V (kN)")
    plt.title("Shear Force Diagram")
    plt.grid(True,alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(OUT/"shear_force.png",dpi=250); plt.close()

    return {"X":X,"W":W,"M":M,"V":V,
            "w_max":W[i],"x_wmax":X[i]}
