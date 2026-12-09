import argparse
import os
import numpy as np
import torch
from systems import SYSTEMS
from models import *
from simulate import *
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_checkpoint(path, model):
    """Load weights into an existing model (in-place)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"  Loaded checkpoint (epoch {checkpoint.get('epoch', '?')})")
    else:
        model.load_state_dict(checkpoint)
        print("  Loaded legacy state_dict")


def compute_gt_energy(traj, system_name):
    """Compute true energy along a trajectory."""
    sys = SYSTEMS[system_name]
    return sys["hamiltonian"](traj, sys["masses"], **sys["params"])


def compute_phnn_energy(traj, model):
    """Compute the energy predicted by a P-HNN along a trajectory."""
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


def max_abs_drift(E):
    return float(np.abs(E - E[0]).max())


def mean_abs_drift(E):
    return float(np.abs(E - E[0]).mean())


def relative_max_drift(E):
    ref = np.abs(E[0]) + 1e-8
    return float(np.abs(E - E[0]).max() / ref)


# ---------------------------------------------------------------------------
# Plotting (visual evaluation — single trajectory)
# ---------------------------------------------------------------------------
def plot_phase_space(gt_traj, model_traj, bl_traj, system_name):
    save_dir = "figures"
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    dof = SYSTEMS[system_name]["dof"]
    if dof == 1:
        ax.plot(gt_traj[:, 0], gt_traj[:, 1], "k-", lw=2, label="Ground truth")
        ax.plot(model_traj[:, 0], model_traj[:, 1], "b--", lw=1.5, label="P-HNN")
        ax.plot(bl_traj[:, 0], bl_traj[:, 1], "r--", lw=1.5, label="Baseline")
        ax.set_xlabel("q (position)")
        ax.set_ylabel("v (velocity)")
    else:
        ax.plot(gt_traj[:, 0], gt_traj[:, 1], "k-", lw=2, label="Ground truth")
        ax.plot(model_traj[:, 0], model_traj[:, 1], "b--", lw=1.5, label="P-HNN")
        ax.plot(bl_traj[:, 0], bl_traj[:, 1], "r--", lw=1.5, label="Baseline")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    ax.legend(fontsize=12)
    ax.set_title(f"Phase Space — {system_name}", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"phase_space_{system_name}.pdf"), dpi=150)
    plt.close(fig)
    print(f"  Saved phase_space_{system_name}.pdf")


def plot_energies(gt_traj, model_traj, bl_traj, model, system_name, dt):
    save_dir = "figures"
    os.makedirs(save_dir, exist_ok=True)

    E_gt_true  = compute_gt_energy(gt_traj,    system_name)
    E_mod_true = compute_gt_energy(model_traj, system_name)
    E_bl_true  = compute_gt_energy(bl_traj,    system_name)

    E_gt_phnn  = compute_phnn_energy(gt_traj,    model)
    E_mod_phnn = compute_phnn_energy(model_traj, model)
    E_bl_phnn  = compute_phnn_energy(bl_traj,    model)

    t = np.arange(len(E_gt_true)) * dt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)

    ax = axes[0]
    ax.plot(t, E_gt_true,  "k-", lw=2,   label="Ground truth")
    ax.plot(t, E_mod_true, "b-", lw=1.5, label="P-HNN")
    ax.plot(t, E_bl_true,  "r-", lw=1.5, label="Baseline")
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel(r"$H_{\mathrm{true}}$", fontsize=12)
    ax.set_title("Ground-truth energy", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(t, E_gt_phnn,  "k-", lw=2,   label="Ground truth")
    ax.plot(t, E_mod_phnn, "b-", lw=1.5, label="P-HNN")
    ax.plot(t, E_bl_phnn,  "r-", lw=1.5, label="Baseline")
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel(r"$H_\theta$", fontsize=12)
    ax.set_title("P-HNN Hamiltonian", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"Energy Conservation — {system_name}", fontsize=14)
    fig.tight_layout()
    path = os.path.join(save_dir, f"energy_{system_name}.pdf")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_state_error(gt_traj, model_traj, bl_traj, system_name, dt):
    save_dir = "figures"
    os.makedirs(save_dir, exist_ok=True)

    err_model = np.linalg.norm(model_traj - gt_traj, axis=1)
    err_bl    = np.linalg.norm(bl_traj    - gt_traj, axis=1)
    t = np.arange(len(gt_traj)) * dt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, err_model, "b-", lw=1.5, label="P-HNN")
    ax.plot(t, err_bl,    "r-", lw=1.5, label="Baseline")
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel(r"$\|x(t) - x_{\mathrm{GT}}(t)\|$", fontsize=12)
    ax.set_title(f"State Error — {system_name}", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, f"state_error_{system_name}.pdf")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def _load_models(system_name):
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


# ---------------------------------------------------------------------------
# Evaluation entry points
# ---------------------------------------------------------------------------
def evaluate_visual(system_name, t_span, dt, rng):
    """Single-trajectory visual evaluation."""
    print(f"\n{'=' * 20} Visual evaluation: {system_name} {'=' * 20}")
    model, baseline, dof = _load_models(system_name)

    t_eval, gt_traj, x0 = sys_rollout(system_name, t_span, dt, rng)
    n_steps = int((t_span[1] - t_span[0]) // dt)
    print(f"  Initial state: {x0}")
    print(f"  Rolling out {n_steps} steps (dt={dt}, T={t_span})")

    _, model_traj = model_rollout(model, dof, x0, t_span, dt)
    _, bl_traj    = model_rollout(baseline, dof, x0, t_span, dt)

    plot_phase_space(gt_traj, model_traj, bl_traj, system_name)
    plot_energies(gt_traj, model_traj, bl_traj, model, system_name, dt)
    plot_state_error(gt_traj, model_traj, bl_traj, system_name, dt)


def evaluate_stat(system_name, t_span, dt, n_traj, seed=1):
    """
    Multi-trajectory statistical evaluation aligned with common HNN literature
    (Greydanus et al. 2019; matched-integrator studies).

    Reports mean ± std of:
      - Trajectory MSE (full state)
      - Time-mean L2 state error
      - Final L2 state error
      - Max absolute true-energy drift
      - Mean absolute true-energy drift
      - Relative max true-energy drift
      - Max / mean absolute learned-H drift (on the model’s own trajectory)
    """
    print(f"\n{'=' * 20} Statistical evaluation: {system_name} ({n_traj} traj) {'=' * 20}")
    model, baseline, dof = _load_models(system_name)
    rng = np.random.default_rng(seed)

    keys = [
        "mod_traj_mse", "bl_traj_mse",
        "mod_state_mean", "bl_state_mean",
        "mod_state_final", "bl_state_final",
        "mod_true_maxdrift", "bl_true_maxdrift",
        "mod_true_meandrift", "bl_true_meandrift",
        "mod_true_reldrift", "bl_true_reldrift",
        "mod_phnn_maxdrift", "bl_phnn_maxdrift",
        "mod_phnn_meandrift", "bl_phnn_meandrift",
    ]
    records = {k: [] for k in keys}
    n_valid = 0

    for _ in range(n_traj):
        try:
            _, gt_traj, x0 = sys_rollout(system_name, t_span, dt, rng)
            _, model_traj = model_rollout(model, dof, x0, t_span, dt)
            _, bl_traj    = model_rollout(baseline, dof, x0, t_span, dt)

            if not (np.isfinite(gt_traj).all() and
                    np.isfinite(model_traj).all() and
                    np.isfinite(bl_traj).all()):
                continue

            # Trajectory MSE (mean over time and state dimensions)
            records["mod_traj_mse"].append(np.mean((model_traj - gt_traj) ** 2))
            records["bl_traj_mse"].append(np.mean((bl_traj - gt_traj) ** 2))

            # State L2 errors
            err_mod = np.linalg.norm(model_traj - gt_traj, axis=1)
            err_bl  = np.linalg.norm(bl_traj - gt_traj, axis=1)
            records["mod_state_mean"].append(err_mod.mean())
            records["bl_state_mean"].append(err_bl.mean())
            records["mod_state_final"].append(err_mod[-1])
            records["bl_state_final"].append(err_bl[-1])

            # True energy drifts
            E_mod_true = compute_gt_energy(model_traj, system_name)
            E_bl_true  = compute_gt_energy(bl_traj, system_name)
            records["mod_true_maxdrift"].append(max_abs_drift(E_mod_true))
            records["bl_true_maxdrift"].append(max_abs_drift(E_bl_true))
            records["mod_true_meandrift"].append(mean_abs_drift(E_mod_true))
            records["bl_true_meandrift"].append(mean_abs_drift(E_bl_true))
            records["mod_true_reldrift"].append(relative_max_drift(E_mod_true))
            records["bl_true_reldrift"].append(relative_max_drift(E_bl_true))

            # Learned Hamiltonian drifts (evaluated on each model’s own rollout)
            E_mod_phnn = compute_phnn_energy(model_traj, model)
            E_bl_phnn  = compute_phnn_energy(bl_traj, model)
            records["mod_phnn_maxdrift"].append(max_abs_drift(E_mod_phnn))
            records["bl_phnn_maxdrift"].append(max_abs_drift(E_bl_phnn))
            records["mod_phnn_meandrift"].append(mean_abs_drift(E_mod_phnn))
            records["bl_phnn_meandrift"].append(mean_abs_drift(E_bl_phnn))

            n_valid += 1
        except Exception:
            continue

    if n_valid == 0:
        print("  No valid trajectories obtained.")
        return

    print(f"  Valid trajectories: {n_valid}/{n_traj}\n")
    print(f"{'Metric':<32} {'P-HNN mean':>14} {'P-HNN std':>14} {'Baseline mean':>14} {'Baseline std':>14}")
    print("-" * 90)

    def row(label, mod_key, bl_key):
        m = np.array(records[mod_key])
        b = np.array(records[bl_key])
        print(f"{label:<32} {m.mean():>14.6e} {m.std():>14.6e} {b.mean():>14.6e} {b.std():>14.6e}")

    row("Trajectory MSE",               "mod_traj_mse",      "bl_traj_mse")
    row("State L2 error (time-mean)",   "mod_state_mean",    "bl_state_mean")
    row("State L2 error (final)",       "mod_state_final",   "bl_state_final")
    row("True energy max drift",        "mod_true_maxdrift", "bl_true_maxdrift")
    row("True energy mean drift",       "mod_true_meandrift","bl_true_meandrift")
    row("True energy rel. max drift",   "mod_true_reldrift", "bl_true_reldrift")
    row("H_θ max drift",                "mod_phnn_maxdrift", "bl_phnn_maxdrift")
    row("H_θ mean drift",               "mod_phnn_meandrift","bl_phnn_meandrift")
    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate P-HNN vs baseline")
    parser.add_argument("--n_steps", type=int, default=3000)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--n_traj", type=int, default=100,
                        help="Number of trajectories for statistical evaluation")
    parser.add_argument("--mode", type=str, default="both",
                        choices=["visual", "stat", "both"])
    args = parser.parse_args()

    rng = np.random.default_rng(1)
    t_span = (0.0, args.n_steps * args.dt)

    for system_name in SYSTEMS.keys():
        if args.mode in ("visual", "both"):
            evaluate_visual(system_name, t_span, args.dt, rng)
        if args.mode in ("stat", "both"):
            evaluate_stat(system_name, t_span, args.dt, n_traj=args.n_traj, seed=1)


if __name__ == "__main__":
    main()