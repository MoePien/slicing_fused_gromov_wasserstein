# Slicing Fused Gromov-Wasserstein (SFGW)

This repository contains code accompanying the paper on **Slicing Fused Gromov-Wasserstein (SFGW)** distances, which introduces a novel slicing technique for the Gromov–Wasserstein (GW) and Fused Gromov–Wasserstein (FGW) distances.

---

## Abstract

The Gromov–Wasserstein (GW) distance and its fused extension (FGW) are powerful tools for comparing heterogeneous data. Their computation is, however, challenging since both distances are based on non-convex, quadratic optimal transport (OT) problems. Leveraging 1D OT, the `sliced Gromov-Wasserstein' (SGW) has been proposed to lower the computational burden. Unfortunately, this sliced version is restricted to Euclidean geometry and loses invariance to isometries, strongly limiting its application in practice.  

To overcome these issues, we propose a novel slicing technique for GW as well as for FGW that is based on an appropriate lower bound, hierarchical OT, and suitable quadrature rules for the underlying 1D OT problems. Our novel sliced FGW significantly reduces the numerical effort while remaining invariant to isometric transformations and allowing the comparison of arbitrary geometries. We show that our new distance actually defines a pseudo-metric for structured spaces that bounds FGW from below and study its interpolation properties between sliced Wasserstein and GW.  

Since we avoid the underlying quadratic program, our sliced distance is numerically more robust and reliable than the original GW and FGW distance, especially in the context of shape retrieval and graph isomorphism testing.

---

## Features

- Efficient **sliced FGW computation** for arbitrary structured spaces
- Invariant to **isometric transformations**
- Applications include:
  - Shape retrieval
  - Graph isomorphism testing
  - Graph and structured data comparison
- Supports **barycenter computation** and hierarchical OT


## Repository Structure

├── 2d_Barycenters.ipynb # Experiments for barycenters of 2D measures
├── FGW_Plans.ipynb # Exploration of FGW transport plans
├── GraphIsomorphismDetection.ipynb # Graph isomorphism detection experiments
├── SFTLB_Time_Test.ipynb # Timing, efficiency tests and plots for sliced FGW
├── ShapeClassification.ipynb # Shape classification experiments using SFGW
├── graph_distances.py # Core implementations of GW/FGW distance computations
├── utils_LGW.py # Utilities from `Linear GW', see https://github.com/Gorgotha/LGW/tree/master
├── utils_eval.py # Evaluation functions for experiments
├── utils_optim.py # Optimization routines for OT problems
├── .gitignore
├── LICENSE
└── README.md

## Usage

Graph comparison: Run GraphIsomorphismDetection.ipynb

Shape retrieval / classification: Run ShapeClassification.ipynb

Barycenter computation: Run 2d_Barycenters.ipynb

Efficiency and timing tests: Run SFTLB_Time_Test.ipynb

## Citation

If you use this code in your research, please cite:

```
@article{piening2025sfgw,
  title={Sliced Fused Gromov-Wasserstein Distances for Structured Data},
  author={Piening, Moritz and Beinert, Robert},
  journal={arXiv preprint  	arXiv:2508.02364},
  year={2025}
}
```
