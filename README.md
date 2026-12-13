Author: 
Piotr Guja

# Computer-Assisted Proof (CAP) Verification of Type II Self-Similar Blowup Profile for 3D Navier-Stokes Equations

## Overview
This repository contains the numerical profile data and rigorous interval-arithmetic verification source codes (CPU and CUDA) for a Type II self-similar blowup profile $U(\xi)$ with scaling parameters $\alpha = 0.4$, $\beta = 0.6$, and viscosity $\nu = 0.01$.

## Repository Contents
- `profile_U.txt` — Numerical grid data ($\xi, U(\xi), U^{\prime}(\xi), U^{\prime\prime}(\xi)$) across 2045 grid points.
* `main.cpp` — Standalone CPU interval-arithmetic verification suite (`CPUInterval`), Sobolev discretization error bounds ($C_S = 0.125$), and $C^2$ asymptotic tail stitching verification at $\xi_{\text{match}} = 3.00$.
* `kernel.cu` — CUDA GPU implementation of the interval verification kernel.
* `generate_profile.cpp` — Numerical solver generating the self-similar profile grid.

## Compilation & Execution (CPU)
No external dependencies are required. Compile with any standard C++11+ compiler:
```bash
g++ -O3 main.cpp -o verify_cap
./verify_cap
