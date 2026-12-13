# Coarse-graining code for mono-dispersed discrete particle systems

## Introduction

This repository converts 3-dimensional DEM data for a mono-dispersed particle system into continuum fields: coarse-grained density, velocity, and stress tensor.

The implementation is an efficient Numba version of the original NumPy script.  The expensive particle/contact loops are compiled and the batch of coarse-graining nodes is evaluated in parallel with `numba.prange`.

The derivation of the coarse-graining formulae is documented in [my personal blog](https://ives0721.github.io/2024/07/30/DEM%E7%B2%97%E7%B2%92%E5%8C%96/). The main module is a single python file named `DEM_CG_mono.py`.

Here we also left a simple test file `test_DEM_CG.py`, it reads a raw file of DEM data (`[Silo_0100]W5_H150_L30_D10_d1.bz2.pkl`) to demonstrate the usage of the package.

> [!NOTE]  
> The corase-graining code has been used in my article:  
> 
> > Huang, Y., Yang, G., Jing, L. & Yao, Q. **Role of boundary slip in silo discharge: Insights from lattice boltzmann modeling of dense granular flows**. _Phys. Rev. E_ 114, 065406 (2026). DOI: 10.1103/kxvj-448k  
> 
> The full text is also available at [here](https://ives0721.github.io/LBGrain-SlipSilo-PRE/).


## Requirements

- Python 3.10 or newer 
  (tested with Python 3.11)
- NumPy
- Numba


## Input data structures

`CG_mono_3D` is constructed from the particle and contact arrays.  All particle/contact indices used internally are array row indices. The `ball_id` array supplies the mapping from external DEM ball IDs to those rows.

| Argument           | Shape / dtype         | Meaning                                                                |
|--------------------|-----------------------|------------------------------------------------------------------------|
| `rho`              | `float`               | Particle density (constant for a mono-dispersed system).               |
| `pos`              | `(N, 3) float64`      | Particle centre positions.                                             |
| `vel`              | `(N, 3) float64`      | Particle velocities.                                                   |
| `radius`           | `(N,) float64`        | Particle radii.                                                        |
| `ball_id`          | `(N,) integer`        | External IDs of the particles.                                         |
| `contact_force`    | `(C, 3) float64`      | Contact force vectors.                                                 |
| `contact_branch`   | `(C, 3) float64`      | Centre-to-centre vector from the first to the second contact-end ball. |
| `contact_end_ball` | `(C, 2) integer`      | External ball IDs of the two ends of each contact.                     |
| `in_flow`          | `(N,) bool`, optional | Mask selecting the particles used in the coarse graining.              |
| `dp`               | `float`, optional     | Mean particle diameter.  Defaults to `2 * mean(radius)`.               |


Here `N` is the number of particles and `C` is the number of contacts.

After construction, set the cuboid domain and periodicity:

```python
cg.set_domain(
    xlim=(-L / 2, L / 2),
    ylim=(-W / 2, W / 2),
    zlim=(0.0, H),
    periodic_flag=(False, True, False),
)
```

The optional `search_width_coef` controls the pre-filter radius `search_width_coef * w`.  It must be larger than the Gaussian cut-off coefficient `3.0`; the default is `7.0`.

## Batch coarse-graining API

### Input

```python
rho, U, sigma = cg.get_CG_data(points, w)
```

- `points`: a `list[np.ndarray]`, tuple of 3-vectors, or an `np.ndarray` with shape `(M, 3)`.  Each item is one coarse-graining centre `R = (x, y, z)` in the same coordinate system as `pos`.
- `w`: scalar Gaussian coarse-graining width. Weinhart et al. recommend $w \in [0.75 d_p, 1.25 d_p]$.

A single `(3,)` vector is still accepted for backward compatibility and returns one scalar/vector/tensor result.

### Output

| Return value | Shape               | Meaning                                            |
|--------------|---------------------|----------------------------------------------------|
| `rho`        | `(M,) float64`      | Coarse-grained density at every input point.       |
| `U`          | `(M, 3) float64`    | Coarse-grained velocity at every input point.      |
| `sigma`      | `(M, 3, 3) float64` | Coarse-grained stress tensor at every input point. |

If a single point is passed, the outputs are `float`, `(3,)`, and `(3, 3)` respectively.

## Minimal example

```python
import bz2
import pickle
import numpy as np
from DEM_CG_mono import CG_mono_3D

# Load DEM data.  The example file is distributed with this repository.
with bz2.BZ2File("[Silo_0100]W5_H150_L30_D10_d1.bz2.pkl", "rb") as f:
    data = pickle.load(f)

d_p = 1.0e-3
L, W, H = 30 * d_p, 5 * d_p, 150 * d_p

cg = CG_mono_3D(
    rho=2650.0,
    pos=data["pos"],
    vel=data["vel"],
    radius=data["radius"],
    ball_id=data["ids"],
    contact_force=data["contact_force"],
    contact_branch=data["contact_branch"],
    contact_end_ball=data["contact_end_ball"],
    in_flow=data["inflow"],
    dp=d_p,
)
cg.set_domain(
    (-L / 2, L / 2),
    (-W / 2, W / 2),
    (0.0, H),
    (False, True, False),
)
cg.search_width_coef = 4.0

# One batch call evaluates all coarse-graining points in parallel.
points = [
    np.array([x, y, z], dtype=np.float64)
    for x in np.arange(-L / 2 + d_p / 2, L / 2, d_p)
    for y in np.arange(-W / 2, W / 2 + 0.1 * d_p, d_p)
    for z in np.arange(d_p, 1.9 * d_p, d_p)
]

rho, U, sigma = cg.get_CG_data(points, w=d_p)
print(rho.shape)    # (M,)
print(U.shape)      # (M, 3)
print(sigma.shape)  # (M, 3, 3)
```

To keep the same container format as the example test script `test_DEM_CG.py`:

```python
result_dtype = np.dtype([
    ("rho", np.float64),
    ("U", (np.float64, 3)),
    ("sigma", (np.float64, (3, 3))),
])
cg_data = np.zeros(X.shape, dtype=result_dtype)
# Assign rho[n], U[n], sigma[n] to the mesh cell corresponding to points[n].
```

## Performance notes

- The first call to `get_CG_data` includes Numba JIT compilation, so it is slower than subsequent calls.
- After compilation, all requested points are processed by one parallel kernel.  On the included 180-point test case the batch computation takes only a fraction of a second on a typical multi-core CPU.
- The contact-weight integral uses a 200-interval composite Simpson rule, which is evaluated inside Numba without SciPy or temporary Python calls.

## Reference

1. Weinhart, T., Labra, C., Luding, S., & Ooi, J. Y. (2016). **Influence of coarse-graining parameters on the analysis of DEM simulations of silo flow**. *Powder Technology*, 293, 138–148. DOI:10.1016/j.powtec.2015.11.052.
2. Breard, E. C. P., Dufek, J., Fullard, L., & Carrara, A. (2020). **The Basal Friction Coefficient of Granular Flows With and Without Excess Pore Pressure: Implications for Pyroclastic Density Currents, Water‐Rich Debris Flows, and Rock and Submarine Avalanches**. *Journal of Geophysical Research: Solid Earth*, 125(12), e2020JB020203. DOI:10.1029/2020JB020203.
