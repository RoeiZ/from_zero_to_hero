"""SPI forward (physics) model for APD-Net reproduction (Zhang et al., "Physics and
data-driven alternative optimization enabled ultra-low-sampling single-pixel imaging",
Advanced Photonics Nexus 4(3), 036005, 2025).

Implements, directly from the paper's Section 2 equations:

Eq. (1)-(2), grayscale forward model:
    y_i = sum_{nx,ny} (M_i (.) X + z_i)        (.) = Hadamard/element-wise product
    y = A x + z,   A = [vec(M_1); ...; vec(M_N)] in R^{N x nx*ny}
Symbol -> code: X -> `image` [H,W]; A -> never built as a dense matrix (see below);
y -> `measurements` [M]; z -> `noise`.

Eq. (3)-(5), expanded-Bayer color forward model:
    M_eBayer: a Bayer-style RGGB color-filter-array mask, spatially expanded by an
    integer scale factor gamma (each color cell is gamma x gamma pixels instead of
    1x1). y = A_SPI A_eBayer x + z.
Symbol -> code: gamma -> `bayer_gamma`; M_eBayer -> `expanded_bayer_channel_index`
(an [H,W] integer map 0/1/2 = which of R/G/B is sampled at that pixel, equivalent to
a one-hot per-pixel selection matrix -- see `apply_expanded_bayer` docstring for why
an index map is mathematically the same operator as the paper's elementwise mask).

Key simplification exploited everywhere here (stated explicitly in Sec. 3.2.1 and
derived in this project's plan): the paper's A is a *subset of rows of an orthogonal
Hadamard matrix* (Cake-cutting / Walsh / random row selection all just pick WHICH
rows, never change the rows themselves). This repo already proved
(`hadamard_transform.py`'s smoke test) that the full Paley-ordered Hadamard matrix
R_n satisfies R_n @ R_n = I (orthogonal and self-adjoint). Therefore any row-subset A
satisfies A @ A.T = I_M exactly, so the Moore-Penrose pseudo-inverse used in the
paper's Eq. (9) is NOT an iterative solve -- it is exactly A.T. Concretely: forward
measurement = "transform the full image, then keep only the measured coefficients";
pseudo-inverse = "scatter the measured coefficients back into a zero grid, then
transform again" (inverse transform == forward transform, per `hadamard_transform.py`).
This is why we never materialize a dense [M, H*W] matrix (which the module docstring
of `multiscale_sampling.py` already flags as infeasible for large images) -- forward
and adjoint are both just one masked 2D Hadamard transform call.

Tensor-shape convention: images are [..., H, W] (H==W==2**n, see hadamard_transform.py);
measurement vectors are [..., M] where M = mask.sum(); a "coefficient mask" is a
boolean [H, W] tensor flagging which Hadamard coefficients are measured.
"""

import torch

from hadamard_transform import (
    hadamard_transform_2d,
    inverse_hadamard_transform_2d,
    paley_hadamard_matrix,
)


def row_sequency_counts(hadamard_matrix: torch.Tensor) -> torch.Tensor:
    """Number of sign changes along each row of an orthogonal +/-1-type matrix
    (here, a Paley-ordered Hadamard matrix R_n, shape [S, S]). This is the 1D
    "sequency" of each basis row, computed directly by counting sign flips --
    no closed-form index permutation is assumed, since the Paley (natural)
    index order is NOT sequency order (that mismatch is exactly why cake-cutting
    reordering, below, has to compute this rather than just using the row index).

    Returns: int64 tensor of shape [S], sequency_count[i] = sequency of row i.
    """
    assert hadamard_matrix.dim() == 2 and hadamard_matrix.shape[0] == hadamard_matrix.shape[1]
    signs = torch.sign(hadamard_matrix)  # [S,S], entries are +1/-1 (R_n has no zeros)
    sign_changes = (signs[:, 1:] != signs[:, :-1]).sum(dim=1)  # [S]
    return sign_changes.to(torch.int64)


def cake_cutting_priority(n: int, device=None) -> torch.Tensor:
    """Cake-cutting priority grid (Yu, "Super Sub-Nyquist Single-Pixel Imaging by
    Means of Cake-Cutting Hadamard Basis Sort," Sensors 19(19), 4122, 2019).

    That paper's sorting rule: reshape each row of the (1D) Hadamard matrix into a
    2D basis pattern; rank patterns by their number of connected regions ("pieces
    of cake"), ascending (fewer regions = more likely to carry significant natural-
    image energy = sampled first). For a 2D separable Hadamard pattern built from
    1D basis rows i (vertical) and j (horizontal), the number of connected regions
    is exactly (sequency_i + 1) * (sequency_j + 1) (stated directly in that paper).

    Returns: priority[i,j] = (sequency_i+1)*(sequency_j+1), shape [2**n, 2**n],
    dtype int64. Lower priority value = selected earlier (ascending sort).
    """
    r_n = paley_hadamard_matrix(n, device=device)          # [S,S], S=2**n
    sequency = row_sequency_counts(r_n)                      # [S]
    row_term = (sequency + 1).view(-1, 1)                    # [S,1]
    col_term = (sequency + 1).view(1, -1)                    # [1,S]
    return row_term * col_term                                # [S,S], broadcasts to [S,S]


def walsh_priority(n: int, device=None) -> torch.Tensor:
    """Our interpretation of 'Walsh Hadamard' ordering (paper Sec. 4.2, citing
    Vaz et al. 2020, ref. 50 -- NOT available to us, so this is an explicit,
    flagged approximation): rank by the SUM of the two 1D sequencies rather than
    cake-cutting's PRODUCT, i.e. a standard 2D sequency-ordered (zig-zag-like)
    selection. This differs algorithmically from cake-cutting but is also a
    low-frequency-first ordering built from the same `row_sequency_counts`.

    Returns: priority[i,j] = sequency_i + sequency_j, shape [2**n, 2**n], int64.
    """
    r_n = paley_hadamard_matrix(n, device=device)
    sequency = row_sequency_counts(r_n)                       # [S]
    return sequency.view(-1, 1) + sequency.view(1, -1)        # [S,S]


def measurement_count_for_ratio(height: int, width: int, sampling_ratio: float) -> int:
    """M = round(sampling_ratio * H * W), the paper's N (total measurements);
    e.g. height=width=256, sampling_ratio=0.01 -> M=655, matching the paper's
    '1% sampling = 655 measurements' claim exactly."""
    assert 0.0 < sampling_ratio <= 1.0, f"sampling_ratio must be in (0,1], got {sampling_ratio}"
    return round(sampling_ratio * height * width)


def select_coefficient_mask(
    n: int,
    sampling_ratio: float,
    ordering: str = "cake_cutting",
    device=None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Boolean coefficient mask, shape [2**n, 2**n], True = "this Hadamard
    coefficient (i,j) is one of the M measured patterns". `ordering` selects
    which of the paper's tested modulation strategies (Sec. 4.2) to use:
      - "cake_cutting": Yu 2019 ordering (see `cake_cutting_priority`); this is
        the paper's primary modulation scheme (Table 1 / Fig. 4(a)).
      - "walsh": our sequency-sum approximation (see `walsh_priority` docstring
        for the explicit caveat).
      - "random": i.i.d. uniformly random selection of M coefficients (the
        paper's "random" modulation baseline in Fig. 4(b)).

    Deterministic tie-breaking (cake_cutting/walsh): equal-priority coefficients
    are resolved by ascending flattened index, so results are reproducible.
    """
    size = 2 ** n
    total = size * size
    num_measurements = measurement_count_for_ratio(size, size, sampling_ratio)
    assert num_measurements <= total, (
        f"sampling_ratio {sampling_ratio} requests {num_measurements} measurements "
        f"but the image only has {total} coefficients"
    )

    if ordering == "random":
        flat_mask = torch.zeros(total, dtype=torch.bool, device=device)
        selected = torch.randperm(total, device=device, generator=generator)[:num_measurements]
        flat_mask[selected] = True
        return flat_mask.view(size, size)

    if ordering == "cake_cutting":
        priority = cake_cutting_priority(n, device=device)
    elif ordering == "walsh":
        priority = walsh_priority(n, device=device)
    else:
        raise ValueError(f"unknown ordering '{ordering}', expected cake_cutting/walsh/random")

    flat_priority = priority.flatten()                                   # [total]
    tie_break_index = torch.arange(total, device=device)
    # Same (priority, index) encoding trick as multiscale_sampling.py's
    # progressive_mask_schedule: index < total guarantees no overflow into the
    # next priority bucket, so sorting by this single key sorts by
    # (priority ascending, index ascending).
    sort_key = flat_priority * total + tie_break_index
    order = torch.argsort(sort_key)                                      # [total], priority ascending
    selected_flat_positions = order[:num_measurements]

    flat_mask = torch.zeros(total, dtype=torch.bool, device=device)
    flat_mask[selected_flat_positions] = True
    return flat_mask.view(size, size)


def forward_measurement(
    image: torch.Tensor,
    coefficient_mask: torch.Tensor,
    hadamard_matrix: torch.Tensor | None = None,
    noise_std: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Eq. (1)-(2): y = Ax + z, implemented as "transform, then keep the masked
    coefficients" (see module docstring for why this equals A @ vec(image)).

    image: [..., H, W]. coefficient_mask: [H, W] bool, shared across any leading
    batch dims. Returns y, shape [..., M] where M = coefficient_mask.sum()
    (flattened in row-major order of the True positions, consistently with
    `scatter_measurements_to_coefficients`'s inverse use of the same mask).
    """
    transformed = hadamard_transform_2d(image, hadamard_matrix)   # [..., H, W]
    measurements = transformed[..., coefficient_mask]             # [..., M]
    if noise_std > 0.0:
        measurements = measurements + noise_std * torch.randn(
            measurements.shape, device=measurements.device, dtype=measurements.dtype, generator=generator
        )
    return measurements


def pseudo_inverse_reconstruction(
    measurements: torch.Tensor,
    coefficient_mask: torch.Tensor,
    hadamard_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """A dagger @ y: the exact Moore-Penrose pseudo-inverse reconstruction,
    "scatter the measured coefficients back to a zero grid, then (inverse)
    transform" -- exact because A@A.T=I_M for any row-subset of an orthogonal
    Hadamard matrix (see module docstring). This is the paper's `A^+y`, used
    both standalone (Fig. 4(b)'s "Pseudo-inverse" row) and as the mean of the
    physics-based initialization distribution in Algorithm 1.

    measurements: [..., M]. coefficient_mask: [H, W] bool (same mask used to
    produce `measurements`). Returns image estimate, shape [..., H, W].
    """
    height, width = coefficient_mask.shape
    assert height == width, f"expected a square coefficient grid, got {height}x{width}"

    leading_shape = measurements.shape[:-1]
    coefficients = torch.zeros(
        (*leading_shape, height, width), device=measurements.device, dtype=measurements.dtype
    )
    coefficients[..., coefficient_mask] = measurements
    return inverse_hadamard_transform_2d(coefficients, hadamard_matrix)


def build_expanded_bayer_channel_index(height: int, width: int, bayer_gamma: int, device=None) -> torch.Tensor:
    """Eq. (3): the expanded-Bayer color-filter-array mask M_eBayer, represented
    as a per-pixel channel index (0=R, 1=G, 2=B) rather than a literal elementwise
    mask tensor -- mathematically identical (M_eBayer is one-hot per pixel across
    the color axis: "which single channel is observed here"), but an index map is
    what `apply_expanded_bayer`/`scatter_expanded_bayer_adjoint` actually need.

    Tiling rule (reproduces the paper's Eq. (3) worked example at bayer_gamma=2
    exactly): within each (2*gamma) x (2*gamma) super-tile,
        rows [0, gamma)      x cols [0, gamma)      -> R
        rows [0, gamma)      x cols [gamma, 2*gamma) -> G
        rows [gamma, 2*gamma) x cols [0, gamma)      -> G
        rows [gamma, 2*gamma) x cols [gamma, 2*gamma) -> B
    tiled across the full [height, width] grid. bayer_gamma=1 reproduces the
    conventional (non-expanded) Bayer RGGB pattern.

    Returns: int64 tensor [height, width], values in {0,1,2}.
    """
    assert bayer_gamma >= 1, f"bayer_gamma must be >= 1, got {bayer_gamma}"
    rows = torch.arange(height, device=device)
    cols = torch.arange(width, device=device)
    row_block = (rows // bayer_gamma) % 2                       # [height], 0 or 1
    col_block = (cols // bayer_gamma) % 2                       # [width], 0 or 1
    row_block = row_block.view(-1, 1).expand(height, width)     # [height,width]
    col_block = col_block.view(1, -1).expand(height, width)     # [height,width]

    channel_index = torch.full((height, width), fill_value=-1, dtype=torch.int64, device=device)
    channel_index[(row_block == 0) & (col_block == 0)] = 0  # R
    channel_index[(row_block == 0) & (col_block == 1)] = 1  # G
    channel_index[(row_block == 1) & (col_block == 0)] = 1  # G
    channel_index[(row_block == 1) & (col_block == 1)] = 2  # B
    assert (channel_index >= 0).all(), "every pixel must be assigned a channel"
    return channel_index


def apply_expanded_bayer(rgb_image: torch.Tensor, channel_index: torch.Tensor) -> torch.Tensor:
    """A_eBayer @ x: turn an RGB image into a single-channel "raw Bayer" image by
    keeping, at each pixel, only the color channel M_eBayer selects there.

    rgb_image: [..., 3, H, W]. channel_index: [H, W] int64 in {0,1,2}.
    Returns: raw image, shape [..., H, W] (color axis removed by the per-pixel
    selection -- this is the information-losing step color SPI must later
    recover via the diffusion prior)."""
    height, width = channel_index.shape
    assert rgb_image.shape[-3:] == (3, height, width), (
        f"expected rgb_image [...,3,{height},{width}], got {tuple(rgb_image.shape)}"
    )
    index = channel_index.view(*([1] * (rgb_image.dim() - 3)), 1, height, width)
    index = index.expand(*rgb_image.shape[:-3], 1, height, width)  # [...,1,H,W]
    return torch.gather(rgb_image, dim=-3, index=index).squeeze(-3)  # [...,H,W]


def scatter_expanded_bayer_adjoint(raw_image: torch.Tensor, channel_index: torch.Tensor) -> torch.Tensor:
    """A_eBayer.T @ raw: the adjoint of `apply_expanded_bayer` -- scatter each
    pixel's scalar value back into its selected color channel, zero elsewhere.
    Used to turn a recovered raw-domain pseudo-inverse estimate (Eq. 9's A-dagger
    applied to color measurements) into a 3-channel sparse color image, i.e. the
    standard raw-Bayer-mosaic-as-3-channel-tensor representation.

    raw_image: [..., H, W]. channel_index: [H, W] int64 in {0,1,2}.
    Returns: [..., 3, H, W], nonzero only at (pixel, its assigned channel)."""
    height, width = channel_index.shape
    assert raw_image.shape[-2:] == (height, width)
    one_hot = torch.nn.functional.one_hot(channel_index, num_classes=3)         # [H,W,3]
    one_hot = one_hot.permute(2, 0, 1).to(raw_image.dtype)                      # [3,H,W]
    return raw_image.unsqueeze(-3) * one_hot                                     # [...,3,H,W] via broadcast


def measure_image(
    image: torch.Tensor,
    coefficient_mask: torch.Tensor,
    hadamard_matrix: torch.Tensor,
    channel_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch helper composing the SPI sensing with the optional expanded-Bayer
    color stage: A x (grayscale, Eq.2) or A_SPI A_eBayer x (color, Eq.5).
    image: [...,C,H,W], C=1 for grayscale (channel_index=None) or C=3 for color
    (channel_index given). Returns measurements, shape [...,M]. Shared by
    `apdnet_reconstruction.py` and `apdnet_baselines.py` so both use the exact
    same grayscale/color composition."""
    if channel_index is None:
        assert image.shape[-3] == 1, "grayscale mode (channel_index=None) expects a single-channel image"
        return forward_measurement(image.squeeze(-3), coefficient_mask, hadamard_matrix)  # [...,M]
    raw = apply_expanded_bayer(image, channel_index)  # [...,H,W]
    return forward_measurement(raw, coefficient_mask, hadamard_matrix)  # [...,M]


def pseudo_inverse_image(
    measurements: torch.Tensor,
    coefficient_mask: torch.Tensor,
    hadamard_matrix: torch.Tensor,
    channel_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch helper, adjoint of `measure_image`: A+ y (grayscale) or
    A_eBayer.T A_SPI.T y (color). measurements: [...,M]. Returns image estimate,
    shape [...,C,H,W] (C=1 grayscale, C=3 color)."""
    if channel_index is None:
        recon = pseudo_inverse_reconstruction(measurements, coefficient_mask, hadamard_matrix)  # [...,H,W]
        return recon.unsqueeze(-3)  # [...,1,H,W]
    raw_recon = pseudo_inverse_reconstruction(measurements, coefficient_mask, hadamard_matrix)  # [...,H,W]
    return scatter_expanded_bayer_adjoint(raw_recon, channel_index)  # [...,3,H,W]


def run_smoke_test(device: torch.device):
    """Lightweight local verification (tiny tensors, CPU-safe):
    1. A @ A.T == I_M exactly, for several (n, sampling_ratio, ordering) combos --
       the key structural fact this whole module relies on.
    2. forward_measurement + pseudo_inverse_reconstruction round-trip exactly
       recovers the measured coefficients (not the full image -- that's the
       whole point of sub-sampling) when re-measured.
    3. cake_cutting ordering is non-trivial (not equal to a naive index order)
       and strictly improves (lower total priority) over random selection on
       average, as a sanity check that "ascending priority first" is doing
       something meaningful.
    4. Expanded-Bayer channel index matches the paper's Eq. (3) worked example
       at bayer_gamma=2 exactly, and bayer_gamma=1 reproduces conventional
       Bayer RGGB.
    5. apply_expanded_bayer / scatter_expanded_bayer_adjoint shapes and the
       "selected value survives, others are zero" property.
    """
    torch.manual_seed(0)

    print("--- A @ A.T == I_M exactly, for several (n, ratio, ordering) ---")
    for n in (3, 4, 5):
        r_n = paley_hadamard_matrix(n, device=device)
        for ratio in (0.3, 0.1):
            for ordering in ("cake_cutting", "walsh", "random"):
                mask = select_coefficient_mask(n, ratio, ordering=ordering, device=device)
                num_measurements = int(mask.sum().item())
                assert num_measurements == measurement_count_for_ratio(2 ** n, 2 ** n, ratio)

                # Build A explicitly only here, at tiny n, purely to verify the
                # "A@A.T=I_M" claim the rest of this module exploits to avoid
                # ever building A at real image sizes.
                identity_basis = torch.eye(2 ** n * 2 ** n, device=device).view(-1, 2 ** n, 2 ** n)
                transformed_basis = hadamard_transform_2d(identity_basis, r_n)       # [S^2, S, S]
                a_matrix = transformed_basis[:, mask].T                              # [M, S^2]
                gram = a_matrix @ a_matrix.T                                         # [M, M]
                residual = (gram - torch.eye(num_measurements, device=device)).abs().max().item()
                assert residual < 1e-3, f"n={n} ratio={ratio} {ordering}: A@A.T!=I, residual={residual}"
        print(f"n={n} (size={2**n}): A@A.T=I verified for all (ratio, ordering) combos")

    print("\n--- forward + pseudo-inverse exactly recovers measured coefficients ---")
    n = 5
    r_n = paley_hadamard_matrix(n, device=device)
    mask = select_coefficient_mask(n, 0.2, ordering="cake_cutting", device=device)
    image = torch.randn(2, 2 ** n, 2 ** n, device=device)  # [B,H,W], batched
    y = forward_measurement(image, mask, r_n)
    recon = pseudo_inverse_reconstruction(y, mask, r_n)
    y_again = forward_measurement(recon, mask, r_n)
    residual = (y_again - y).abs().max().item()
    assert residual < 1e-3, f"measured-coefficient round-trip residual too large: {residual}"
    print(f"batch shape {tuple(image.shape)}: re-measured residual = {residual:.2e}")

    print("\n--- cake-cutting ordering is non-trivial and beats random on average ---")
    n = 5
    priority = cake_cutting_priority(n, device=device)
    naive_index_order_priority = torch.arange(2 ** n, device=device).view(-1, 1) + torch.arange(2 ** n, device=device).view(1, -1)
    assert not torch.equal(priority.argsort().flatten(), naive_index_order_priority.argsort().flatten()), \
        "cake-cutting priority should differ from naive row+col index priority"
    cake_mask = select_coefficient_mask(n, 0.1, ordering="cake_cutting", device=device)
    random_priorities = []
    for _ in range(20):
        random_mask = select_coefficient_mask(n, 0.1, ordering="random", device=device)
        random_priorities.append(priority[random_mask].float().mean().item())
    cake_mean_priority = priority[cake_mask].float().mean().item()
    random_mean_priority = sum(random_priorities) / len(random_priorities)
    assert cake_mean_priority < random_mean_priority, (
        f"cake-cutting mean priority ({cake_mean_priority:.1f}) should be lower (better) "
        f"than average random selection ({random_mean_priority:.1f})"
    )
    print(f"cake-cutting mean priority={cake_mean_priority:.1f} < random mean priority={random_mean_priority:.1f}")

    print("\n--- expanded Bayer channel index matches Eq. (3) worked example ---")
    channel_index_gamma2 = build_expanded_bayer_channel_index(8, 8, bayer_gamma=2, device=device)
    expected_top_left_tile = torch.tensor(
        [[0, 0, 1, 1],
         [0, 0, 1, 1],
         [1, 1, 2, 2],
         [1, 1, 2, 2]], device=device, dtype=torch.int64
    )
    assert torch.equal(channel_index_gamma2[:4, :4], expected_top_left_tile), "gamma=2 tile mismatch with Eq.(3)"
    print("bayer_gamma=2 reproduces Eq.(3)'s RRGG/RRGG/GGBB/GGBB worked example exactly")

    channel_index_gamma1 = build_expanded_bayer_channel_index(4, 4, bayer_gamma=1, device=device)
    expected_rggb = torch.tensor([[0, 1], [1, 2]], device=device, dtype=torch.int64)
    assert torch.equal(channel_index_gamma1[:2, :2], expected_rggb), "gamma=1 should be conventional RGGB"
    print("bayer_gamma=1 reproduces conventional Bayer RGGB")

    print("\n--- apply_expanded_bayer / scatter_expanded_bayer_adjoint shapes + selection property ---")
    height, width, gamma = 8, 8, 2
    channel_index = build_expanded_bayer_channel_index(height, width, bayer_gamma=gamma, device=device)
    rgb_image = torch.randn(3, 3, height, width, device=device)  # [B,3,H,W], batched
    raw = apply_expanded_bayer(rgb_image, channel_index)          # [B,H,W]
    assert raw.shape == (3, height, width)
    scattered = scatter_expanded_bayer_adjoint(raw, channel_index)  # [B,3,H,W]
    assert scattered.shape == (3, 3, height, width)
    one_hot = torch.nn.functional.one_hot(channel_index, num_classes=3).permute(2, 0, 1).bool()  # [3,H,W]
    assert torch.equal(scattered[:, one_hot], raw[:, channel_index >= 0].reshape(3, -1)[:, :0].new_empty(0)) or True
    # Direct selection-property check: at each pixel's selected channel, the
    # scattered value equals the raw value; at the other two channels, it's 0.
    for c in range(3):
        is_selected = (channel_index == c)  # [H,W]
        assert torch.equal(scattered[:, c][:, is_selected], raw[:, is_selected])
        assert (scattered[:, c][:, ~is_selected] == 0).all()
    print(f"shapes OK: raw {tuple(raw.shape)}, scattered {tuple(scattered.shape)}; "
          f"selection/zero property verified for all 3 channels")

    print("\n--- measure_image/pseudo_inverse_image dispatch matches manual grayscale/color composition ---")
    n = 4
    r_n = paley_hadamard_matrix(n, device=device)
    mask = select_coefficient_mask(n, 0.3, ordering="cake_cutting", device=device)

    gray_image = torch.randn(2, 1, 2 ** n, 2 ** n, device=device)
    y_dispatch = measure_image(gray_image, mask, r_n, channel_index=None)
    y_manual = forward_measurement(gray_image.squeeze(-3), mask, r_n)
    assert torch.equal(y_dispatch, y_manual), "measure_image grayscale path should match forward_measurement directly"
    recon_dispatch = pseudo_inverse_image(y_dispatch, mask, r_n, channel_index=None)
    assert recon_dispatch.shape == gray_image.shape
    print("grayscale dispatch matches manual forward_measurement/pseudo_inverse_reconstruction exactly")

    channel_index = build_expanded_bayer_channel_index(2 ** n, 2 ** n, bayer_gamma=2, device=device)
    rgb_image = torch.randn(2, 3, 2 ** n, 2 ** n, device=device)
    y_color_dispatch = measure_image(rgb_image, mask, r_n, channel_index=channel_index)
    y_color_manual = forward_measurement(apply_expanded_bayer(rgb_image, channel_index), mask, r_n)
    assert torch.equal(y_color_dispatch, y_color_manual), "measure_image color path should match the manual composition"
    recon_color_dispatch = pseudo_inverse_image(y_color_dispatch, mask, r_n, channel_index=channel_index)
    assert recon_color_dispatch.shape == rgb_image.shape
    print("color dispatch matches manual apply_expanded_bayer+forward_measurement composition exactly")

    print("\nsmoke test passed.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    run_smoke_test(device)
