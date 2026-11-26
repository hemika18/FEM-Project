"""
Reads the model data and builds the location matrix LM.
Also calculates the length of each element.
"""
import numpy as np

def preprocessor(model):
    model.LM = np.zeros((model.nen*model.ndof, model.nel), dtype=int)

    for e in range(model.nel):
        for a in range(model.nen):
            node = model.CONNECT[a, e] - 1  # convert input node number to 0-based
            for i in range(model.ndof):
                p = a*model.ndof + i
                P = node*model.ndof + i
                model.LM[p, e] = P

    x1 = model.x[model.CONNECT[0]-1]
    x2 = model.x[model.CONNECT[1]-1]
    model.le = x2 - x1

    if np.any(model.le <= 0):
        raise ValueError("Element nodes must be ordered left-to-right with positive length.")

    return model
