"""Discrete elastic rods (DER) with implicit Euler time stepping, air drag and frictional contact.

Python reference of the rod engine of the thread and hair examples (``examples/thread``, ``examples/p_hair``); the native
path (``cpp/rod``, :mod:`src.rod.native`) implements the same algorithm and matches it to solver tolerance
(``tests/test_rod_native.py``).

* :mod:`src.rod.der`: kinematics (reference and material frames, parallel transport, reference twist, curvature
  binormal) and the elastic energies with their exact gradients and Hessians (stretching, bending with natural
  curvature, twisting): Bergou et al. 2008 and 2010, Jawed, Novelia and Reis 2018.
* :mod:`src.rod.forces`: gravity, air drag of a cylinder (Sucker and Brauer 1975), contact with rigid rounded boxes
  (line penalty integrated along the rod) and between rod edges (Tong, Choi, Joo and Jawed 2023), regularised Coulomb
  friction.
* :mod:`src.rod.system`: :class:`~src.rod.system.RodSystem`, several rods, prescribed (clamped) degrees of freedom,
  one implicit Euler step solved by Newton's method with a backtracking line search.
"""
