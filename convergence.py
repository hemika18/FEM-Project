"""
Part 6: mesh convergence
Part 7: higher-order p=5 comparison
"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from global_var import BeamModel
from preprocessor import preprocessor
from elem import elem, elem_p5, hermite_shapes, quintic_shapes
from assembly import assembly
from solve import solve

W_EXACT = 6.052300969053055/1000

def build_model(ne, order):
    x=np.linspace(0,8,ne+1)
    CONNECT=np.vstack((np.arange(1,ne+1),np.arange(2,ne+2)))
    if order==3:
        ndof=2
        bc=np.array([0,2*(ne//2),2*ne])
    else:
        ndof=3
        bc=np.array([0,3*(ne//2),3*ne])

    m=BeamModel(
        x=x,CONNECT=CONNECT,
        E=210e6*np.ones(ne),
        I=120e-6*np.ones(ne),
        q=110*np.ones(ne),
        bc_dof=bc,
        bc_value=np.zeros(3),
        load_dof=np.array([],dtype=int),
        load_value=np.array([])
    )
    m.ndof=ndof
    m.neq=ndof*m.nnp
    return m

def solve_order(ne, order):
    model=preprocessor(build_model(ne,order))
    ndpn=2 if order==3 else 3
    K=np.zeros((model.neq,model.neq))
    F=np.zeros(model.neq)
    d=np.zeros(model.neq)

    for e in range(model.nel):
        if order==3:
            ke,fe=elem(e,model)
        else:
            ke,fe=elem_p5(e,model)
        K,F=assembly(K,F,e,ke,fe,model.LM)

    d,_,_=solve(K,F,model,d)
    shape_fun=hermite_shapes if order==3 else quintic_shapes

    maxw=-np.inf
    xmax=0.0
    for e in range(model.nel):
        Le=model.le[e]
        de=d[model.LM[:,e]]
        x0=model.x[model.CONNECT[0,e]-1]
        for s in np.linspace(0,1,1500,endpoint=(e==model.nel-1)):
            N,_,_=shape_fun(s,Le)
            w=N@de
            if w>maxw:
                maxw=w
                xmax=x0+s*Le
    return maxw,xmax

def main():
    Ns=[2,4,8,16,32,64]
    rows=[]
    for N in Ns:
        w3,x3=solve_order(N,3)
        w5,x5=solve_order(N,5)
        e3=abs(w3-W_EXACT)/W_EXACT*100
        e5=abs(w5-W_EXACT)/W_EXACT*100
        rows.append([N,w3*1000,x3,e3,w5*1000,x5,e5])

    with open("convergence_results.csv","w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["N","p3_wmax_mm","p3_xmax_m","p3_error_percent",
                     "p5_wmax_mm","p5_xmax_m","p5_error_percent"])
        wr.writerows(rows)

    N=np.array([r[0] for r in rows])
    W3=np.array([r[1] for r in rows])
    W5=np.array([r[4] for r in rows])

    # Q6: pure h-refinement - p=3 fixed.
    plt.figure(figsize=(8,5))
    plt.plot(N,W3,"o-",label="p=3 cubic Hermite")
    plt.axhline(W_EXACT*1000,linestyle="--",label="Reference")
    plt.xlabel("Total number of elements, $N_e$")
    plt.ylabel("Maximum deflection (mm)")
    plt.title("h-Refinement: Maximum Deflection vs Number of Elements")
    plt.grid(True,alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("plots/h_refinement.png",dpi=300); plt.close()

    # Q7: pure p-refinement - keep the mesh fixed at N_e=4.
    N_fixed = 4
    w3_fixed,_ = solve_order(N_fixed,3)
    w5_fixed,_ = solve_order(N_fixed,5)
    pvals = np.array([3,5])
    wpvals = np.array([w3_fixed,w5_fixed])*1000

    plt.figure(figsize=(7,5))
    plt.plot(pvals,wpvals,"o-",label=r"$N_e=4$ fixed")
    plt.axhline(W_EXACT*1000,linestyle="--",label="Reference")
    plt.xticks([3,5],["p=3","p=5"])
    plt.xlabel("Polynomial order, $p$")
    plt.ylabel("Maximum deflection (mm)")
    plt.title("p-Refinement: Maximum Deflection at Fixed Mesh ($N_e=4$)")
    plt.grid(True,alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig("plots/p_refinement.png",dpi=300); plt.close()

    print("\nN   p3 wmax(mm)   p3 err(%)   p5 wmax(mm)   p5 err(%)")
    for r in rows:
        print(f"{int(r[0]):2d}  {r[1]:12.6f}  {r[3]:10.6e}  {r[4]:12.6f}  {r[6]:10.6e}")

if __name__=="__main__":
    main()
