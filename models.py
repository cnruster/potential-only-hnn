import torch
import torch.nn as nn
from typing import Sequence, Union


def _as_mass_tensor(masses: Union[Sequence[float], torch.Tensor], dof: int) -> torch.Tensor:
    """Convert masses to a 1-D positive tensor of length `dof`.

    Accepts a tuple / list / other sequence or a 1-D tensor.
    Raises ValueError on illegal values.
    """
    if isinstance(masses, torch.Tensor):
        t = masses.detach().float().flatten()
    else:
        t = torch.as_tensor(masses, dtype=torch.float32).flatten()

    if t.numel() != dof:
        raise ValueError(f"masses must have length {dof} (got {t.numel()})")
    if not torch.all(t > 0):
        raise ValueError("all masses must be strictly positive")
    return t


class ResidualBlock(nn.Module):
    """Simple residual block: Linear → GELU → Linear + skip connection."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x + residual


class P_HNN_MLP(nn.Module):
    """Potential-Only HNN with MLP backbone.

    Args:
        dof: degrees of freedom (dimension of q and of the predicted acceleration).
        masses: sequence (tuple/list/...) or 1-D tensor of positive masses, length = dof.
        hidden_dim: width of hidden layers.
        n_layers: number of hidden layers.
    """

    def __init__(
        self,
        dof: int,
        masses: Union[Sequence[float], torch.Tensor],
        hidden_dim: int = 128,
        n_layers: int = 3,
    ):
        super().__init__()
        self.dof = dof
        self.register_buffer("masses", _as_mass_tensor(masses, self.dof))

        layers = [nn.Linear(self.dof, hidden_dim), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, 1, bias=False))  # translation invariance
        self.net = nn.Sequential(*layers)

    def potential(self, q: torch.Tensor) -> torch.Tensor:
        """Scalar potential V(q). q: (batch, dof)."""
        return self.net(q)

    def hamiltonian(self, x: torch.Tensor) -> torch.Tensor:
        """H = T + V. x: (batch, 2*dof) = (q, v)."""
        q = x[:, : self.dof]
        v = x[:, self.dof :]
        T = 0.5 * (self.masses * v**2).sum(dim=-1, keepdim=True)
        V = self.potential(q)
        return T + V

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict acceleration a. x: (batch, 2*dof)."""
        q = x[:, : self.dof].requires_grad_(True)
        V = self.potential(q)
        dV = torch.autograd.grad(V.sum(), q, create_graph=True)[0]
        a = -dV / self.masses
        return a


class P_HNN_Res(nn.Module):
    """Potential-Only HNN with residual backbone.

    Args:
        dof: degrees of freedom (dimension of q and of the predicted acceleration).
        masses: sequence (tuple/list/...) or 1-D tensor of positive masses, length = dof.
        hidden_dim: width of residual blocks.
        n_layers: number of residual blocks.
    """

    def __init__(
        self,
        dof: int,
        masses: Union[Sequence[float], torch.Tensor],
        hidden_dim: int = 128,
        n_layers: int = 3,
    ):
        super().__init__()
        self.dof = dof
        self.register_buffer("masses", _as_mass_tensor(masses, self.dof))

        self.input_proj = nn.Linear(self.dof, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim) for _ in range(n_layers)]
        )
        self.output_norm = nn.RMSNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, 1, bias=False)  # translation invariance

    def potential(self, q: torch.Tensor) -> torch.Tensor:
        """Scalar potential V(q). q: (batch, dof)."""
        x = self.input_proj(q)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x)
        return self.output_proj(x)

    def hamiltonian(self, x: torch.Tensor) -> torch.Tensor:
        """H = T + V. x: (batch, 2*dof) = (q, v)."""
        q = x[:, : self.dof]
        v = x[:, self.dof :]
        T = 0.5 * (self.masses * v**2).sum(dim=-1, keepdim=True)
        V = self.potential(q)
        return T + V

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict acceleration a. x: (batch, 2*dof)."""
        q = x[:, : self.dof].requires_grad_(True)
        V = self.potential(q)
        dV = torch.autograd.grad(V.sum(), q, create_graph=True)[0]
        a = -dV / self.masses
        return a


# ---------------------------------------------------------------------------
# Baseline classes (direct acceleration predictors)
# They match the training interface: forward(x) -> a, with x = (q, v)
# ---------------------------------------------------------------------------

class Baseline_MLP(nn.Module):
    """Plain MLP that directly predicts acceleration from (q, v)."""

    def __init__(self, dof: int, hidden_dim: int = 128, n_layers: int = 3):
        super().__init__()
        self.dof = dof
        layers = [nn.Linear(2 * self.dof, hidden_dim), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, self.dof))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Baseline_Res(nn.Module):
    """Residual network that directly predicts acceleration from (q, v)."""

    def __init__(self, dof: int, hidden_dim: int = 128, n_layers: int = 3):
        super().__init__()
        self.dof = dof
        self.input_proj = nn.Linear(2 * self.dof, hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(n_layers)])
        self.output_norm = nn.RMSNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, self.dof)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x)
        return self.output_proj(x)


# ---------------------------------------------------------------------------
# Registry of the four supported model classes
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    "P_HNN_MLP": P_HNN_MLP,
    "P_HNN_Res": P_HNN_Res,
    "Baseline_MLP": Baseline_MLP,
    "Baseline_Res": Baseline_Res,
}