"""
merge_state_error.py

Generate a single figure with the three state-error plots side-by-side.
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


def plot_merged_state_error(t_span, dt, rng, save_path="figures/state_error_merged.pdf"):
    systems = list(SYSTEMS.keys())          # ['spring', 'pendulum', 'twobody']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)

    for ax, system_name in zip(axes, systems):
        model, baseline, dof = load_models(system_name)

        _, gt_traj, x0 = sys_rollout(system_name, t_span, dt, rng)
        _, model_traj = model_rollout(model, dof, x0, t_span, dt)
        _, bl_traj = model_rollout(baseline, dof, x0, t_span, dt)

        err_model = np.linalg.norm(model_traj - gt_traj, axis=1)
        err_bl = np.linalg.norm(bl_traj - gt_traj, axis=1)
        t = np.arange(len(gt_traj)) * dt

        ax.plot(t, err_model, "b-", lw=1.5, label="P-HNN")
        ax.plot(t, err_bl, "r-", lw=1.5, label="Baseline")
        ax.set_xlabel("Time")
        ax.set_ylabel(r"$\|x(t) - x_{\mathrm{GT}}(t)\|$")
        ax.set_title(system_name.capitalize(), fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    t_span = (0.0, 3000 * 0.05)
    plot_merged_state_error(t_span, dt=0.05, rng=rng)