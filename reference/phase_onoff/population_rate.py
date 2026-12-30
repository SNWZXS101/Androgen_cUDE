import numpy as np
def population_rate(phase, s):
    s = np.asarray(s, dtype=float)
    if np.any(~np.isfinite(s)) or np.any((s < 0) | (s > 180)): raise ValueError('s must be finite and within 0–180 days')
    x = s/180.0
    if phase.upper() == 'ON': return 0.707360020327672*np.exp(10.8320950596492*x*(2*x + np.exp(x))*np.exp(-np.exp(x)))/(819.023313962762*x + np.exp(x))
    if phase.upper() == 'OFF': return (x + 0.229879013235385)*np.exp(-2.75170509994837*np.exp(-38.8065242029652*x))*np.exp(-0.30330487424903*np.exp(x))
    raise ValueError('phase must be ON or OFF')
