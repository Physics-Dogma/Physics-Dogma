"""Geometrically and materially nonlinear, quasi-static model of the grasped object.

Total Lagrangian finite elements (10-node tetrahedra) with a compressible neo-Hookean
material, rigid-plane penalty contact with optional regularised Coulomb friction, a
Newton solver with line search and load-step cutting, and a POD-Galerkin reduced model
with ECSW hyper-reduction. The linear finger code in ``src.fem`` / ``src.rom`` is not
touched; this package only reuses its element library (shape functions, quadrature)
and the quadratic-mesh promotion of ``src.geometry.finger``.
"""
