"""
merge_energy.py

Generate a single figure with the three energy plots stacked vertically.
Each system occupies one row with two panels:
  left  = ground-truth energy
  right = P-HNN Hamiltonian
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from systems import SYSTEMS
from models import P_HNN_MLP, Baseline_MLP
from simulate import sys_rollout, model_rollout


def load_checkpoint(path, model):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)


def load_models(system_name):
    sys = SYSTEMS[system_name]
    dof = sys["dof"]
    masses = sys["masses"]
    hidden_dim = 60
    n_layers = 3
    model_dir = "models"

    model = P_HNN_MLP(dof, masses, hidden_dim, n_layers)
    load_checkpoint(os.path.join(model_dir, f"P_HNN_MLP-{system_name}.pt"), model)

    baseline = Baseline_MLP(dof, hidden_dim, n_layers)
    load_checkpoint(os.path.join(model_dir, f"Baseline_MLP-{system_name}.pt"), baseline)

    return model, baseline, dof


def compute_gt_energy(traj, system_name):
    sys = SYSTEMS[system_name]
    return sys["hamiltonian"](traj, sys["masses"], **sys["params"])


def compute_phnn_energy(traj, model):
    model.eval()
    with torch.no_grad():
        if not torch.is_tensor(traj):
            state = torch.as_tensor(
                traj, dtype=torch.float32, device=next(model.parameters()).device
            )
        else:
            state = traj.to(dtype=torch.float32, device=next(model.parameters()).device)
        energy = model.hamiltonian(state)
    return energy.detach().cpu().numpy().reshape(-1)


def plot_merged_energy(t_span, dt, rng, save_path="figures/energy_merged.pdf"):
    systems = list(SYSTEMS.keys())          # spring, pendulum, twobody
    fig, axes = plt.subplots(3, 2, figsize=(10, 12), sharex=True)

    for row, system_name in enumerate(systems):
        model, baseline, dof = load_models(system_name)

        _, gt_traj, x0 = sys_rollout(system_name, t_span, dt, rng)
        _, model_traj = model_rollout(model, dof, x0, t_span, dt)
        _, bl_traj = model_rollout(baseline, dof, x0, t_span, dt)

        # True energies
        E_gt_true = compute_gt_energy(gt_traj, system_name)
        E_mod_true = compute_gt_energy(model_traj, system_name)
        E_bl_true = compute_gt_energy(bl_traj, system_name)

        # Learned Hamiltonian
        E_gt_phnn = compute_phnn_energy(gt_traj, model)
        E_mod_phnn = compute_phnn_energy(model_traj, model)
        E_bl_phnn = compute_phnn_energy(bl_traj, model)

        t = np.arange(len(E_gt_true)) * dt

        # Left panel: ground-truth energy
        ax = axes[row, 0]
        ax.plot(t, E_gt_true, "k-", lw=2, label="Ground truth")
        ax.plot(t, E_mod_true, "b-", lw=1.5, label="P-HNN")
        ax.plot(t, E_bl_true, "r-", lw=1.5, label="Baseline")
        ax.set_ylabel(r"$H_{\mathrm{true}}$")
        ax.set_title(f"{system_name.capitalize()} — true energy", fontsize=11)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(fontsize=9)

        # Right panel: P-HNN Hamiltonian
        ax = axes[row, 1]
        ax.plot(t, E_gt_phnn, "k-", lw=2, label="Ground truth")
        ax.plot(t, E_mod_phnn, "b-", lw=1.5, label="P-HNN")
        ax.plot(t, E_bl_phnn, "r-", lw=1.5, label="Baseline")
        ax.set_ylabel(r"$H_\theta$")
        ax.set_title(f"{system_name.capitalize()} — $H_\\theta$", fontsize=11)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(fontsize=9)

    # Common x-label on the bottom row
    for ax in axes[-1, :]:
        ax.set_xlabel("Time")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    t_span = (0.0, 3000 * 0.05)
    plot_merged_energy(t_span, dt=0.05, rng=rng)