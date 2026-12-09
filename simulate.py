import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from systems import SYSTEMS


def sys_adaptor(system_name: str, x: np.ndarray) -> np.ndarray:
    """Adaptor for scipy.integrate.solve_ivp using a system from SYSTEMS.

    Args:
        system_name: key in the SYSTEMS registry.
        x:           numpy array of shape (2*dof,) = packed state [q, v]

    Returns:
        numpy array of shape (2*dof,) = [v, a]
    """
    system = SYSTEMS[system_name]
    dof = system["dof"]
    assert x.shape[0] == 2 * dof

    masses = system["masses"]
    params = system["params"]
    acceleration_fn = system["acceleration"]

    # full packed state is exactly what the new acceleration interface expects
    a = acceleration_fn(x, masses, **params)
    a = np.asarray(a).reshape(-1)

    v = x[dof:]
    return np.concatenate([v, a])


def sys_rollout(system_name, t_span, dt, rng):
    """Integrate a trajectory using scipy (ground truth)."""
    sys = SYSTEMS[system_name]
    dof = sys["dof"]
    masses = sys["masses"]
    params = sys["params"]
    dynamic_fun = lambda t, y: sys_adaptor(system_name, y)

    t_eval = np.arange(t_span[0], t_span[1], dt)
    ics = sys["initial_states"](1, rng, masses, **params)
    x0 = ics[0]
    assert len(x0) == 2 * dof
    assert len(dynamic_fun(0.0, x0)) == 2 * dof

    sol = solve_ivp(
        dynamic_fun,
        t_span,
        x0,
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-10,
        atol=1e-10,
    )

    return t_eval, sol.y.T, x0


def model_rollout(model, dof: int, x0, t_span, dt):
    """4th-order Forest–Ruth (symplectic) rollout.

    Works for both P-HNN (autograd) and baseline models.
    Interface identical to the previous version:
        returns (t_eval, traj) with traj of shape (n_steps, 2*dof).
    """
    t_eval = np.arange(t_span[0], t_span[1], dt)
    n_steps = len(t_eval)

    device = next(model.parameters()).device
    x = np.asarray(x0, dtype=np.float64).copy()
    traj = np.empty((n_steps, 2 * dof), dtype=np.float64)
    traj[0] = x

    # Forest–Ruth coefficients
    theta = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    dt1 = theta * dt
    dt2 = (1.0 - 2.0 * theta) * dt

    def acceleration(q, v):
        """a = model([q, v]). Gradients left on for P-HNN autograd."""
        state = np.concatenate([q, v])
        xt = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        a = model(xt).squeeze(0).detach().cpu().numpy()
        return a

    def verlet_step(q, v, a, h):
        """One velocity-Verlet step of size h. Returns new (q, v, a)."""
        v_half = v + 0.5 * h * a
        q_new = q + h * v_half
        a_new = acceleration(q_new, v_half)
        v_new = v_half + 0.5 * h * a_new
        return q_new, v_new, a_new

    q = x[:dof].copy()
    v = x[dof:].copy()
    a = acceleration(q, v)

    for i in range(1, n_steps):
        # Forest–Ruth = Verlet(dt1) → Verlet(dt2) → Verlet(dt1)
        q, v, a = verlet_step(q, v, a, dt1)
        q, v, a = verlet_step(q, v, a, dt2)
        q, v, a = verlet_step(q, v, a, dt1)

        traj[i, :dof] = q
        traj[i, dof:] = v

    return t_eval, traj


def spline_vel_acc(t_eval, positions, dof):
    """Compute velocities and accelerations at the knots via natural cubic splines.

    Fits a natural cubic spline to each position coordinate and evaluates the
    first and second derivatives at the sample times. Natural boundary conditions
    force the second derivative to zero at the two endpoints.

    Args:
        t_eval: (n,) array of sample times (strictly increasing).
        positions: (n, state_dim) array; only the first `dof` columns are used
                   as the position coordinates q (velocities are not assumed
                   to be measurable).
        dof: number of degrees of freedom (position dimension).

    Returns:
        velocities: (n, dof) array of first derivatives of q at the knots.
        accelerations: (n, dof) array of second derivatives of q at the knots.
                       The first and last rows are exactly zero.
    """
    assert positions.shape[1] >= dof
    q = positions[:, :dof]

    vels = np.empty_like(q)
    accels = np.empty_like(q)
    for i in range(dof):
        spline = CubicSpline(t_eval, q[:, i], bc_type="natural")
        vels[:, i] = spline(t_eval, nu=1)
        accels[:, i] = spline(t_eval, nu=2)

    return vels, accels


def gen_simulate_data(system_name, n_trajectories, t_span, dt, rng):
    """Generate trajectory data for a physical system used for training.

    Integrates n_trajectories from the system's initial conditions, then
    recovers velocities and accelerations from the position time series via
    natural cubic splines. Endpoint samples (where the spline forces zero
    second derivative) are discarded.

    Returns:
        pos_vels: (N, 2*dof) tensor of [q, v] at interior knots.
        accels:   (N, dof)   tensor of accelerations at the same knots.
    """
    sys = SYSTEMS[system_name]
    dof = sys["dof"]
    masses = sys["masses"]
    params = sys["params"]
    dynamic_fun = lambda t, y: sys_adaptor(system_name, y)

    t_eval = np.arange(t_span[0], t_span[1], dt)
    ics = sys["initial_states"](n_trajectories, rng, masses, **params)

    pos_vel_list = []
    accel_list = []

    for i in range(n_trajectories):
        sol = solve_ivp(
            dynamic_fun,
            t_span,
            ics[i],
            t_eval=t_eval,
            method="DOP853",
            rtol=1e-10,
            atol=1e-10,
        )
        assert sol.success, f"Integration failed for trajectory {i}: {sol.message}"

        # sol.y has shape (state_dim, n_times); we only need the positions
        positions = sol.y.T[:, :dof]                       # (n_times, dof)
        vels, accels = spline_vel_acc(t_eval, positions, dof)

        # Drop the two endpoints (natural spline forces a = 0 there)
        positions = positions[1:-1]
        vels = vels[1:-1]
        accels = accels[1:-1]

        pos_vel_list.append(np.concatenate([positions, vels], axis=1))
        accel_list.append(accels)

    pos_vels = torch.from_numpy(np.concatenate(pos_vel_list, axis=0)).float()
    accels = torch.from_numpy(np.concatenate(accel_list, axis=0)).float()

    return pos_vels, accels, masses


def gen_anal_data(system_name, n_trajectories, t_span, dt, rng):
    """Generate trajectory data using analytically computed accelerations.

    Returns:
        pos_vels: (N, 2*dof) tensor of [q, v]
        accels:   (N, dof)   tensor of analytic accelerations
    """
    sys = SYSTEMS[system_name]
    dof = sys["dof"]
    masses = sys["masses"]
    params = sys["params"]
    dynamic_fun = lambda t, y: sys_adaptor(system_name, y)

    t_eval = np.arange(t_span[0], t_span[1], dt)
    ics = sys["initial_states"](n_trajectories, rng, masses, **params)

    pos_vel_list = []
    accel_list = []

    for i in range(n_trajectories):
        sol = solve_ivp(
            dynamic_fun,
            t_span,
            ics[i],
            t_eval=t_eval,
            method="DOP853",
            rtol=1e-10,
            atol=1e-10,
        )
        assert sol.success, f"Integration failed for trajectory {i}: {sol.message}"

        states = sol.y.T                          # (n_times, 2*dof) = [q, v]
        derivs = np.vstack([dynamic_fun(0.0, s) for s in states])  # (n_times, 2*dof) = [v, a]

        pos_vel_list.append(states)
        accel_list.append(derivs[:, dof:])        # a only

    pos_vels = torch.from_numpy(np.concatenate(pos_vel_list, axis=0)).float()
    accels   = torch.from_numpy(np.concatenate(accel_list, axis=0)).float()

    return pos_vels, accels, masses