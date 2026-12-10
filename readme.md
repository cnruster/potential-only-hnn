# Potential-only Hamiltonian Neural Networks (P-HNNs)

Hamiltonian neural networks typically require both positions and momenta as inputs. In many practical settings, however, only position trajectories are observed. To recover the velocities and accelerations required by a Hamiltonian formulation we fit a natural cubic spline to each observed trajectory and evaluate its first and second derivatives at interior knots. In addition, the great majority of classical Hamiltonian systems are separable and possess linear momenta, so that the kinetic energy is completely determined by a small set of constant masses. We therefore introduce Potential-only Hamiltonian Neural Networks (P-HNNs), in which those masses are treated as fixed parameters and a neural network is used solely to represent the potential energy. The network is trained by matching the accelerations implied by Hamilton’s equations to the spline-derived target accelerations. Because the kinetic energy is analytic, the model contains far fewer parameters than a full or fully networked separable Hamiltonian network, yet it retains the long-horizon energy conservation characteristic of Hamiltonian models. Experiments on standard synthetic benchmarks confirm that the resulting P-HNNs preserve energy over long horizons while remaining accurate under position-only observations.

## Features

- Potential-only architecture: fixed analytic kinetic energy (masses) + neural network for the potential
- Training from position-only trajectories via natural cubic spline differentiation
- Acceleration-matching loss derived from Hamilton’s equations
- 4th-order Forest–Ruth symplectic integrator for long-horizon roll-outs
- Comparison against a standard MLP baseline
- Single-trajectory visualizations and multi-trajectory statistics (energy drift, trajectory MSE, etc.)

## Repository Structure

```
├── models/                  # saved checkpoints (*.pt)
├── figures/                 # generated plots
├── systems.py               # system definitions (Hamiltonians, masses, parameters)
├── models.py                # P_HNN_MLP and Baseline_MLP
├── simulate.py              # ground-truth and model roll-outs
├── train.py                 # training script
├── evaluate.py              # visual + statistical evaluation
└── README.md
```

## Installation

```
git clone <your-repo-url>
cd <repo-name>
pip install torch numpy matplotlib scipy
```

## Training
```
python train.py --system pendulum --epochs 2000
```

Supported systems are defined in systems.py (currently spring, pendulum, twobody).
Checkpoints are written to models/P_HNN_MLP-<system>.pt and models/Baseline_MLP-<system>.pt.

## Evaluation
```
python evaluate.py --mode both --n_traj 50
```

### Only plots
```
python evaluate.py --mode visual
```

### Only statistics
```
python evaluate.py --mode stat --n_traj 100
```
Figures are saved under figures/. 
Statistical tables (mean ± std of trajectory MSE, energy drifts, etc.) are printed to stdout.

## Citation

If you use this code in your research, please cite the following paper:

```bibtex
@article{cheng2026potential,
  title   = {Learning Potential-Only Hamiltonian Neural Networks from Position-Only Data},
  author  = {Cheng, Yiping},
  journal = {arXiv preprint arXiv:2612.15103},
  year    = {2026}}
```

## Contact

**Yiping Cheng**  
School of Automation and Intelligence  
Beijing Jiaotong University, Beijing 100044, China  

📧 **Email:** [ypcheng@bjtu.edu.cn](mailto:ypcheng@bjtu.edu.cn)  
🐙 **GitHub:** [github.com/cnruster](https://github.com/cnruster)  

Found a bug or have a suggestion? Please open an issue or reach out — feedback is always welcome.

## Acknowledgments

This repository is derived from the Hamiltonian Neural Network implementation by [strangecradles](https://github.com/strangecradles/hamiltonian-nn).  
While the code has been extensively rewritten for Potential-only Hamiltonian Neural Networks and position-only training, the original structure, systems, and evaluation design provided the starting point.

## License

MIT License. See LICENSE for details.

