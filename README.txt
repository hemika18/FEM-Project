ME3180 GROUP 13 - FINAL FEM CODE

Files:
- global_var.py       : model data container
- input_group13.py    : Group 13 input data and mesh
- preprocessor.py     : LM matrix and element lengths
- elem.py             : p=3 cubic Hermite + p=5 quintic C1 element
- assembly.py         : global K and F assembly
- solve.py            : support constraints, solution, reactions
- postprocessor.py    : deflection, moment, shear and plots
- main.py             : main 16-element p=3 run
- reference.py        : analytical/reference values (if present)
- convergence.py      : Q6 h-refinement and Q7 p=5 study
- q7.py               : dedicated Question 7 p=3 vs p=5 run (single Q7 plot)

Run from the code folder:
    python main.py
    python convergence.py
    python q7.py

Main mesh: N_e = 16, so h = 8/16 = 0.5 m.
Q7 p-refinement: keep N_e = 4 fixed and compare p=3 with p=5.
The p=5 element uses six nodal quantities per element:
    [w1, theta1, kappa1, w2, theta2, kappa2],
where theta = dw/dx and kappa = d2w/dx2.

No supplementary p=3/p=5 comparison plot is included in the final submission.
