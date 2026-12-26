"""Balanced 2^3 factorial design for A, H and C."""
from itertools import product

FACTORS = ("A", "H", "C")

def factorial_design(levels=(0.0, 1.0)):
    if len(levels) != 2:
        raise ValueError("This first implementation requires exactly two levels")
    return [
        {"A": a, "H": h, "C": c}
        for a, h, c in product(levels, repeat=3)
    ]

def design_matrix(rows):
    """Full-rank saturated 2^3 design matrix using 0/1 coded factors."""
    return [
        [1, r["A"], r["H"], r["C"], r["A"]*r["H"],
         r["A"]*r["C"], r["H"]*r["C"], r["A"]*r["H"]*r["C"]]
        for r in rows
    ]
