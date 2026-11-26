import numpy as np
import matplotlib.pyplot as plt
from convergence import solve_order, W_EXACT

# Question 7: p-refinement at fixed mesh
NE = 4

w3, x3 = solve_order(NE, 3)
w5, x5 = solve_order(NE, 5)

e3 = abs(w3 - W_EXACT) / W_EXACT * 100
e5 = abs(w5 - W_EXACT) / W_EXACT * 100

print("Q7 - P-REFINEMENT")
print("------------------")
print(f"Fixed mesh: N_e = {NE}")
print(f"p = 3: w_max = {w3*1000:.6f} mm, x = {x3:.6f} m, error = {e3:.6f}%")
print(f"p = 5: w_max = {w5*1000:.6f} mm, x = {x5:.6f} m, error = {e5:.6f}%")
print(f"Reference: w_max = {W_EXACT*1000:.6f} mm")

p = [3, 5]
w = [w3 * 1000, w5 * 1000]

plt.figure(figsize=(7, 5))
plt.plot(p, w, 'o-')
plt.axhline(W_EXACT * 1000, linestyle='--', label='Reference')
plt.xticks([3, 5])
plt.xlabel('Polynomial order, p')
plt.ylabel('Maximum deflection (mm)')
plt.title('Question 7: p-Refinement at Fixed Mesh N_e = 4')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('q7_p_refinement.png', dpi=300)
plt.show()
