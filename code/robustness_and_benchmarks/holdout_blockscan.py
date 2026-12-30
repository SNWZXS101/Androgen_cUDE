"""Blockwise integration for the temporal holdout fits."""

import argparse
import holdout
from vectorization_check import vector


def fast_integrate(t, rho, bar, a0, p0, mu, S, tau, alpha):
    return vector(t, rho, bar, a0, p0, mu, S, tau, alpha, 0.064)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True, choices=["joint", "a_only", "simple"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=2000)
    a = p.parse_args()
    holdout.s.integrate = fast_integrate
    holdout.run(a.kind, a.epochs, a.resume)
