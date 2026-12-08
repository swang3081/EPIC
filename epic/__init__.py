"""EPIC: Early Prevention of self-Intersections in neural Cloth simulation.

The EPIC-specific code lives here; the simulator, data pipeline and physical energies are SENC's (repository root).
  - criterions/postcvpr/mataug/minkowski_penalty.py : the Minkowski separation penalty E_M (per-frame loss)
  - epic/onsets.py         : gradient-free roll-outs, intersection detector, onset-state rebuild
  - epic/adjoint.py        : truncated adjoint sweep (BPTT with recompute) through the cloth-state chain
  - epic/inserted_bptt.py  : inserted, onset-targeted BPTT (iBPTT) on top of the regular SENC training loop
  - epic/val_body.py       : validation on SMPL NEUTRAL (the body the original SENC ground truth was simulated on)
"""
