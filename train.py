import argparse
import os
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from models import *
from systems import SYSTEMS
from simulate import gen_simulate_data
from typing import Sequence, Union, Dict


def prepare_dataset(system_name, n_trajectories, t_span, dt, rng, train_frac=0.8):
    """Generate trajectory data and return shuffled train/test TensorDatasets.

    The leading dimension of the generated arrays is treated as the sample
    dimension. Samples are randomly permuted before the train/test split.
    """
    print(f"\n{'=' * 20} Preparing dataset for {system_name} {'=' * 20}")
    pos_vels, accels, masses = gen_simulate_data(
        system_name, n_trajectories, t_span, dt, rng
    )

    dlen = pos_vels.shape[0]
    idx = rng.permutation(dlen)

    split = int(train_frac * dlen)
    train_idx, test_idx = idx[:split], idx[split:]

    train_ds = TensorDataset(pos_vels[train_idx], accels[train_idx])
    test_ds = TensorDataset(pos_vels[test_idx], accels[test_idx])

    print(f"Data: {len(train_ds)} train, {len(test_ds)} test samples")
    return train_ds, test_ds, accels.shape[1], masses


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    model_class: str,
    model_name: str,
    train_ds,
    test_ds,
    dof: int,
    masses: Union[Sequence[float], torch.Tensor],
    hidden_dim: int,
    n_layers: int,
    rng,
    epochs: int,
    lr: float,
    batch_size: int,
    resume: bool = True,
) -> tuple[nn.Module, Dict[str, list]]:
    """Train a P-HNN or baseline model and save a checkpoint.

    model_class must be one of:
        "P_HNN_MLP", "P_HNN_Res", "Baseline_MLP", "Baseline_Res"

    If a previously saved checkpoint for that model_class exists and
    resume=True, the model weights, epoch count and history are loaded
    and training continues. The checkpoint stores the state_dict, the
    total epochs trained so far, and the loss history.
    """
    if model_class not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_class '{model_class}'. "
            f"Expected one of {list(MODEL_REGISTRY.keys())}"
        )

    print(f"\n{'=' * 20} Training {model_class} on {model_name} {'=' * 20}")

    # ---- construct model according to class name ----
    cls = MODEL_REGISTRY[model_class]
    if model_class.startswith("P_HNN"):
        model = cls(dof, masses, hidden_dim, n_layers)
    else:
        # baselines do not take masses
        model = cls(dof, hidden_dim, n_layers)

    print(f"\n--- {parameter_count(model)} parameters ---")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # ---- checkpoint path uses the model class name ----
    save_dir = "models"
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"{model_class}-{model_name}.pt")

    start_epoch = 0
    history: Dict[str, list] = {"train_loss": [], "test_loss": []}

    if resume and os.path.isfile(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            start_epoch = checkpoint.get("epoch", start_epoch)
            history = checkpoint.get("history", history)
            print(f"Resumed from epoch {start_epoch}")
        else:
            # legacy pure state_dict
            model.load_state_dict(checkpoint)
            print(f"Loaded legacy weights (starting epoch kept at {start_epoch})")
    else:
        print(f"Starting from epoch {start_epoch} (no checkpoint or resume=False)")

    # ---- training loop ----
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        epoch_loss = 0.0
        for x, y in train_loader:
            pred = model(x)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        model.eval()
        test_loss = 0.0
        # enable_grad is required for P-HNN (autograd through the potential)
        with torch.enable_grad():
            for x, y in test_loader:
                pred = model(x)
                test_loss += loss_fn(pred, y).item()

        train_avg = epoch_loss / len(train_loader)
        test_avg = test_loss / max(len(test_loader), 1)
        history["train_loss"].append(train_avg)
        history["test_loss"].append(test_avg)

        if (epoch + 1) % 200 == 0:
            print(f"  Epoch {epoch + 1:4d} | "
                  f"train: {train_avg:.6e} | test: {test_avg:.6e}")

    # ---- save checkpoint ----
    total_epochs = start_epoch + epochs
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": total_epochs,
        "history": history,
    }
    torch.save(checkpoint, ckpt_path)
    print(f"Saved checkpoint at epoch {total_epochs} → {ckpt_path}")

    return model, history


def main():
    parser = argparse.ArgumentParser(description="Train all models on all systems")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--hidden-dim", type=int, default=60)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    for system_name in SYSTEMS:
        train_ds, test_ds, dof, masses = prepare_dataset(
            system_name, 50, (0, 20), 0.05, rng, 0.8
        )

        for model_name in MODEL_REGISTRY:
            train_model(
                model_name,
                system_name,
                train_ds,
                test_ds,
                dof,
                masses,
                hidden_dim=args.hidden_dim,
                n_layers=args.n_layers,
                rng=rng,
                epochs=args.epochs,
                lr=args.lr,
                batch_size=args.batch_size,
                resume=False,
            )


if __name__ == "__main__":
    main()