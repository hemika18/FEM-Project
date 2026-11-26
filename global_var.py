"""
The following code contains the shared(global) model data.
"""
from dataclasses import dataclass, field
import numpy as np

@dataclass
class BeamModel:
    x: np.ndarray
    CONNECT: np.ndarray
    E: np.ndarray
    I: np.ndarray
    q: np.ndarray                  # uniform distributed load per element (kN/m)
    bc_dof: np.ndarray             # prescribed DOFs, zero-based
    bc_value: np.ndarray
    load_dof: np.ndarray           # nodal point loads (if present), zero-based
    load_value: np.ndarray

    # Derived quantities filled by preprocessor
    LM: np.ndarray = field(default_factory=lambda: np.empty((0,0), dtype=int))
    le: np.ndarray = field(default_factory=lambda: np.empty(0))
    nnp: int = 0
    nel: int = 0
    nen: int = 2
    ndof: int = 2
    neq: int = 0

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.CONNECT = np.asarray(self.CONNECT, dtype=int)
        self.E = np.asarray(self.E, dtype=float)
        self.I = np.asarray(self.I, dtype=float)
        self.q = np.asarray(self.q, dtype=float)
        self.bc_dof = np.asarray(self.bc_dof, dtype=int)
        self.bc_value = np.asarray(self.bc_value, dtype=float)
        self.load_dof = np.asarray(self.load_dof, dtype=int)
        self.load_value = np.asarray(self.load_value, dtype=float)

        self.nnp = len(self.x)
        self.nel = self.CONNECT.shape[1]
        self.neq = self.ndof*self.nnp

    @property
    def EI(self):
        return self.E*self.I
