"""Classical baselines for comparison against APD-Net, matching Table 1's
non-learned rows (pseudo-inverse, GD, TV). PIDL (the learned baseline) is
explicitly out of scope for this pass -- see the project plan.

Pseudo-inverse: exact A+y, already implemented in `apdnet_forward_model.py`
(`pseudo_inverse_image`) -- re-exported here under a baselines-consistent name
only for discoverability; no new math.

Gradient descent (GD, ref. 18, Bian et al. 2018): plain least-squares gradient
descent on ||Ax-y||^2, x <- x - lr * A^T(Ax-y). The paper cites this as a
reference method but does not state its learning rate or iteration count, so
both are exposed as configurable parameters here (NOT paper-sourced numbers).
Note on behavior: because A@A.T=I (orthogonal row-subset, see
apdnet_forward_model.py), one full-strength (lr=1) step from x=0 already equals
the pseudo-inverse exactly; GD is only a *distinct, worse* baseline from
pseudo-inverse when run for a bounded number of steps at a smaller learning
rate, which is the configuration exposed here and is consistent with GD scoring
below pseudo-inverse/TV quality in the paper's own Table 1.

Total variation (TV, ref. 46, Li 2010): the paper cites an ADMM-based TV solver
from Li's thesis, which we do not have in hand. We implement a SIMPLER,
explicitly-flagged substitute: anisotropic TV regularization added as a smoothed
subgradient term to be minimized alongside the data-fidelity term via plain
gradient descent (no proximal/ADMM step). This is a standard, simple TV
minimization scheme, but it is NOT Li 2010's specific algorithm -- flagged here
per the project's research-integrity policy, and should not be used to claim
exact reproduction of the paper's TV numbers in Table 1.
"""

import torch

from apdnet_forward_model import measure_image, pseudo_inverse_image


def reconstruct_pseudo_inverse(
    measurements: torch.Tensor,
    coefficient_mask: torch.Tensor,
    hadamard_matrix: torch.Tensor,
    channel_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """A+y, Table 1/Fig.4(b)'s "Pseudo-inverse" baseline. Thin re-export of
    `apdnet_forward_model.pseudo_inverse_image` for a baselines-consistent name."""
    return pseudo_inverse_image(measurements, coefficient_mask, hadamard_matrix, channel_index)


def reconstruct_gradient_descent(
    measurements: torch.Tensor,
    coefficient_mask: torch.Tensor,
    hadamard_matrix: torch.Tensor,
    image_shape: tuple[int, ...],
    channel_index: torch.Tensor | None = None,
    learning_rate: float = 0.1,
    num_steps: int = 50,
) -> torch.Tensor:
    """Least-squares gradient descent on ||Ax-y||^2 (ref. 18): repeatedly
    x <- x - learning_rate * A^T(Ax-y), starting from x=0. Returns the image
    estimate after `num_steps`, shape `image_shape` ([B,C,H,W])."""
    x = torch.zeros(image_shape, device=measurements.device, dtype=measurements.dtype)
    for _ in range(num_steps):
        residual = measure_image(x, coefficient_mask, hadamard_matrix, channel_index) - measurements  # [B,M]
        gradient = pseudo_inverse_image(residual, coefficient_mask, hadamard_matrix, channel_index)    # [B,C,H,W], = A^T @ residual
        x = x - learning_rate * gradient
    return x


def _anisotropic_tv_gradient(image: torch.Tensor, epsilon: float = 1e-3) -> torch.Tensor:
    """Smoothed subgradient of anisotropic TV(x) = sum |dx/dh| + |dx/dw|,
    approximated as d/dx sqrt((dx/dh)^2 + eps) + d/dx sqrt((dx/dw)^2 + eps) so
    the penalty is differentiable everywhere (standard smoothing trick avoiding
    a true proximal TV solve). image: [...,H,W]. Returns a tensor of the same
    shape (zero-padded at the last row/column, where the forward difference is
    undefined)."""
    diff_h = image[..., 1:, :] - image[..., :-1, :]   # [...,H-1,W]
    diff_w = image[..., :, 1:] - image[..., :, :-1]   # [...,H,W-1]

    grad_h = diff_h / torch.sqrt(diff_h ** 2 + epsilon)  # [...,H-1,W]
    grad_w = diff_w / torch.sqrt(diff_w ** 2 + epsilon)  # [...,H,W-1]

    gradient = torch.zeros_like(image)
    gradient[..., 1:, :] += grad_h
    gradient[..., :-1, :] -= grad_h
    gradient[..., :, 1:] += grad_w
    gradient[..., :, :-1] -= grad_w
    return gradient


def reconstruct_total_variation(
    measurements: torch.Tensor,
    coefficient_mask: torch.Tensor,
    hadamard_matrix: torch.Tensor,
    image_shape: tuple[int, ...],
    channel_index: torch.Tensor | None = None,
    learning_rate: float = 0.1,
    tv_weight: float = 0.05,
    num_steps: int = 200,
) -> torch.Tensor:
    """Minimizes ||Ax-y||^2 + tv_weight * TV(x) via plain gradient descent on a
    smoothed TV term (see `_anisotropic_tv_gradient`) -- an explicitly simplified
    stand-in for the paper's ref. 46 ADMM-based TV solver (see module docstring).
    Starts from the pseudo-inverse estimate (a reasonable, standard warm start;
    not paper-specified). Returns the image estimate, shape `image_shape`."""
    x = pseudo_inverse_image(measurements, coefficient_mask, hadamard_matrix, channel_index)
    for _ in range(num_steps):
        residual = measure_image(x, coefficient_mask, hadamard_matrix, channel_index) - measurements
        data_gradient = pseudo_inverse_image(residual, coefficient_mask, hadamard_matrix, channel_index)
        tv_gradient = _anisotropic_tv_gradient(x)
        x = x - learning_rate * (data_gradient + tv_weight * tv_gradient)
    return x


def run_smoke_test(device: torch.device):
    """Lightweight local verification (tiny tensors, CPU-safe):
    1. GD with learning_rate=1.0 and num_steps=1, starting from x=0, exactly
       equals the pseudo-inverse (the closed-form fact noted in the module
       docstring: a single full-strength step from zero is A^T y exactly).
    2. GD's data-fidelity residual ||Ax-y|| decreases monotonically (or at
       least net-decreases) over iterations at a small, stable learning rate.
    3. TV reconstruction shape correctness, and that its data-fidelity term
       does not explode (stays bounded) relative to the pseudo-inverse start.
    """
    torch.manual_seed(0)

    from apdnet_forward_model import forward_measurement, select_coefficient_mask
    from hadamard_transform import paley_hadamard_matrix

    n = 4  # 16x16
    r_n = paley_hadamard_matrix(n, device=device)
    mask = select_coefficient_mask(n, 0.3, ordering="cake_cutting", device=device)
    batch_size = 2
    image = torch.rand(batch_size, 1, 2 ** n, 2 ** n, device=device)
    y = forward_measurement(image.squeeze(-3), mask, r_n)

    print("--- GD with lr=1, 1 step, from zero == exact pseudo-inverse ---")
    gd_one_step = reconstruct_gradient_descent(
        y, mask, r_n, image_shape=image.shape, learning_rate=1.0, num_steps=1
    )
    pseudo_inverse = reconstruct_pseudo_inverse(y, mask, r_n)
    residual = (gd_one_step - pseudo_inverse).abs().max().item()
    assert residual < 1e-5, f"expected exact match, residual={residual}"
    print(f"max |GD(lr=1,1 step) - pseudo_inverse| = {residual:.2e}")

    print("\n--- GD residual decreases over iterations at a small learning rate ---")
    def data_residual_norm(x):
        return (measure_image(x, mask, r_n) - y).pow(2).sum().item()

    residual_after_5 = data_residual_norm(reconstruct_gradient_descent(y, mask, r_n, image.shape, learning_rate=0.3, num_steps=5))
    residual_after_50 = data_residual_norm(reconstruct_gradient_descent(y, mask, r_n, image.shape, learning_rate=0.3, num_steps=50))
    assert residual_after_50 < residual_after_5, (
        f"GD should reduce data residual with more iterations: after 5 steps={residual_after_5:.4f}, "
        f"after 50 steps={residual_after_50:.4f}"
    )
    print(f"||Ax-y||^2 after 5 steps = {residual_after_5:.4f}, after 50 steps = {residual_after_50:.4f}")

    print("\n--- TV reconstruction: shape + bounded data-fidelity ---")
    tv_recon = reconstruct_total_variation(y, mask, r_n, image_shape=image.shape, num_steps=20)
    assert tv_recon.shape == image.shape
    assert torch.isfinite(tv_recon).all(), "TV reconstruction must not diverge to inf/nan"
    # The pseudo-inverse start has EXACTLY zero data-fidelity residual by
    # construction (A@A.T=I, see apdnet_forward_model.py), so TV's regularization
    # trading some fidelity for smoothness is expected to raise the residual
    # above zero -- the right sanity bound is that it stays small relative to
    # the measurement energy itself (i.e. TV did not diverge/ignore the data term).
    measurement_energy = y.pow(2).sum().item()
    tv_residual = data_residual_norm(tv_recon)
    assert tv_residual < measurement_energy, (
        f"TV's data-fidelity residual ({tv_residual:.4f}) should stay well below the "
        f"measurement energy ({measurement_energy:.4f}) -- it should not ignore the data term"
    )
    print(f"TV reconstruction shape {tuple(tv_recon.shape)} OK, "
          f"||Ax-y||^2 = {tv_residual:.4f} (measurement energy = {measurement_energy:.4f})")

    print("\nsmoke test passed.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    run_smoke_test(device)
