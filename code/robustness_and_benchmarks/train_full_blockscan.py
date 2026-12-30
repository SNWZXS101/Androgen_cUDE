"""Blockwise integration for full-cohort sensitivity analyses."""

import train_full as training
from vectorization_check import vector, scan
import torch


def fast_var(t, rho, bar, a0, p0, mu, S, tau, alpha, lam):
    A, q, X, P = vector(t, rho, bar, a0, p0, mu, S, tau, alpha, lam)
    return A, P


def fast_a(t, rho, a0, lam):
    dt = t[:, 1:] - t[:, :-1]
    return scan(torch.exp(-lam * dt), rho * (-torch.expm1(-lam * dt)) / lam, a0)


if __name__ == "__main__":
    training.integrate_var = fast_var
    training.integrate_androgen = fast_a
    training.main()
