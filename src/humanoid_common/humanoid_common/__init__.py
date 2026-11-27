"""Bottom of the package graph: imports nothing from any other humanoid_* package.

flags (config/features.yaml reader), clip (Clip), kinematics (URDFModel), paths (G1PL_URDF).
Every other package may depend on this one; see test_package_graph.py.
"""
