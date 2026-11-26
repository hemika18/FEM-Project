"""
input -> preprocessor -> element loop -> assembly -> solve -> postprocessor
"""
import numpy as np
from input_group13 import get_model
from preprocessor import preprocessor
from elem import elem
from assembly import assembly
from solve import solve
from postprocessor import postprocessor

# Change ONLY this value for mesh refinement.
NE = 16

def main():
    model = get_model(ne=NE)
    model = preprocessor(model)

    K = np.zeros((model.neq, model.neq))
    F = np.zeros(model.neq)
    d = np.zeros(model.neq)

    # Element calculation and global assembly.
    for e in range(model.nel):
        ke, fe = elem(e, model)
        K, F = assembly(K, F, e, ke, fe, model.LM)

    d, reactions, F = solve(K, F, model, d)
    results = postprocessor(model, d, reactions)

    print("\n\t\tGROUP 13 RESULTS\n")
    print(f"Number of elements = {model.nel}")
    print(f"Number of nodes    = {model.nnp}")
    print(f"EI                 = {model.EI[0]:.3f} kN m^2")
    print("\nSupport reactions:")
    support_nodes = [1, model.nnp//2 + 1, model.nnp]
    for node, dof in zip(support_nodes, model.bc_dof):
        print(f"  Node {node}: {-reactions[dof]:.6f} kN ")

    print(f"\nMaximum deflection = {results['w_max']*1000:.6f} mm")
    print(f"Location           = x = {results['x_wmax']:.6f} m")
    print("\n\n")

if __name__ == "__main__":
    main()
