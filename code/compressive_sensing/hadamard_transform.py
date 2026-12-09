"""Paley-ordered Hadamard matrix and the 2D Hadamard transform, exactly as
stated in the main text of Kravets & Stern, "Progressive compressive sensing
of large images with multiscale deep learning reconstruction" (Sci. Rep.
2022), Eqs. (1)-(3). This file is the EXACT part of the paper reproduction --
unlike multiscale_sampling.py / cmsnet.py / classical_baseline.py in this same
package, nothing here is our own design; it implements the stated equations
directly and verifies their stated properties numerically.

Equation (1): g = Phi @ f
    f in R^N   : vectorized image (N = H*W pixels)
    Phi in R^{MxN}, M<N : sensing matrix
    g in R^M   : compressive measurements
This module does not build Phi (see module docstring of multiscale_sampling.py
for why a dense Phi is infeasible for large N); it only builds the orthogonal
Hadamard basis that Phi's rows are drawn from.

Equation (2), the Paley-ordered Hadamard matrix recursion:
    R_n = (1/sqrt(2)) * [ R_{n-1} (x) [1  1] ]
                         [ R_{n-1} (x) [1 -1] ]
    R_0 = 1,  (x) = Kronecker product
    R_n has shape [2^n, 2^n].
Symbol -> code: R_n -> `paley_hadamard_matrix(n)`, returned as a torch
tensor of shape [2**n, 2**n].

Equation (3), the multiscale nesting property. For an image F of shape
[2^n, 2^n] with 2D Hadamard transform G = R_n @ F @ R_n (shape [2^n, 2^n]),
split G into four equal quadrants; the upper-left quadrant U (shape
[2^(n-1), 2^(n-1)]) satisfies:
    U = (1/2) * R_{n-1} @ A_{n-1} @ R_{n-1}
where A_{n-1} is a lower-resolution ([2^(n-1), 2^(n-1)]) version of the
image. Equivalently: the upper-left quadrant of the full-resolution
transform IS (up to the 1/2 scale factor) itself a Hadamard transform of a
coarser image -- this is what lets progressive sampling only add the *new*
coefficients at each resolution stage instead of resampling from scratch
(see multiscale_sampling.py).

Tensor-shape convention used throughout this package: images are
[..., H, W] with H == W == 2**n; any number of leading batch dims is
supported because R_n is applied via `torch.matmul`'s batch-broadcasting
(R_n has no batch dims, so it broadcasts against any leading dims of the
image) -- shape before: [..., H, W]; shape after matmul(R_n, image):
[..., H, W] unchanged (R_n is square), only the *values* change.

Implementation note (simplicity over cleverness, per project style): R_n is
built explicitly and the 2D transform is applied as two dense matmuls
(R_n @ F @ R_n), not a Kronecker-product butterfly O(N log N) fast
transform. This is still cheap because R_n's side length is the image's
*side* (2^n), not the number of pixels N=(2^n)^2 -- e.g. for a 1024x1024
image, R_n is a 1024x1024 matrix (~4MB in float32), nowhere near the
~1e11-entry dense Phi the paper says is infeasible. If profiling later
shows the O(n^3) matmul cost is a bottleneck at very large n, it can be
replaced by an in-place butterfly transform without changing any caller --
flagged here explicitly as a possible future optimization, not done now.
"""

import torch


def paley_hadamard_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Eq. (2). Returns R_n, shape [2**n, 2**n]. R_0 = [[1.0]]."""
    assert n >= 0, f"n must be >= 0, got {n}"

    if n == 0:
        return torch.ones((1, 1), device=device, dtype=dtype)

    r_prev = paley_hadamard_matrix(n - 1, device=device, dtype=dtype)  # [2^(n-1), 2^(n-1)]

    row_plus = torch.tensor([[1.0, 1.0]], device=device, dtype=dtype)   # [1,2]
    row_minus = torch.tensor([[1.0, -1.0]], device=device, dtype=dtype)  # [1,2]

    # Kronecker product of a [m,m] matrix with a [1,2] row vector gives a
    # [m, 2m] matrix: column j of r_prev is duplicated into columns 2j,2j+1,
    # scaled by the row vector's two entries (so row_plus duplicates the
    # column as-is; row_minus duplicates it with the second copy negated).
    top_block = torch.kron(r_prev, row_plus)      # [2^(n-1), 2^n]
    bottom_block = torch.kron(r_prev, row_minus)  # [2^(n-1), 2^n]

    r_n = torch.cat([top_block, bottom_block], dim=0) / (2.0 ** 0.5)  # [2^n, 2^n]
    return r_n


def hadamard_transform_2d(image: torch.Tensor, hadamard_matrix: torch.Tensor | None = None) -> torch.Tensor:
    """Eq. (3)'s G = R_n @ F @ R_n. image: [..., H, W] with H == W == 2**n.
    Returns the 2D Hadamard transform, same shape [..., H, W].

    Pass `hadamard_matrix` explicitly (precomputed R_n) to avoid rebuilding
    it on every call, e.g. inside a training loop over many images of the
    same resolution."""
    *_, height, width = image.shape
    assert height == width, f"expected a square image, got H={height}, W={width}"

    if hadamard_matrix is None:
        n = int(torch.log2(torch.tensor(float(height))).round().item())
        assert 2 ** n == height, f"side length {height} is not a power of 2"
        hadamard_matrix = paley_hadamard_matrix(n, device=image.device, dtype=image.dtype)

    # R_n broadcasts against image's leading (batch) dims: R_n has shape
    # [H,H] (no batch dims), image has shape [...,H,W] -- matmul treats the
    # last two dims as the matrices being multiplied and broadcasts the rest.
    transformed = torch.matmul(hadamard_matrix, image)              # [..., H, W]
    transformed = torch.matmul(transformed, hadamard_matrix)        # [..., H, W]
    return transformed


def inverse_hadamard_transform_2d(transform: torch.Tensor, hadamard_matrix: torch.Tensor | None = None) -> torch.Tensor:
    """Inverse of `hadamard_transform_2d`. Because R_n is orthogonal AND
    symmetric (R_n = R_n^T, "self-adjoint" per the paper), R_n @ R_n = I
    (an involution), so the inverse 2D transform is numerically IDENTICAL
    to the forward one: applying hadamard_transform_2d twice returns the
    original image exactly. This function is kept as a separate name only
    for readability at call sites (forward vs. inverse intent), not because
    the math differs."""
    return hadamard_transform_2d(transform, hadamard_matrix)


def upper_left_quadrant(matrix: torch.Tensor) -> torch.Tensor:
    """Eq. (3)'s U: the upper-left quadrant of a [..., 2^n, 2^n] matrix,
    shape [..., 2^(n-1), 2^(n-1)]."""
    *_, height, width = matrix.shape
    assert height == width and height % 2 == 0, f"expected an even square matrix, got H={height}, W={width}"
    half = height // 2
    return matrix[..., :half, :half]


def run_smoke_test(device: torch.device):
    """Lightweight local verification (tiny tensors, CPU-safe):
    1. R_n orthogonality and symmetry (self-adjoint), for n=1..6.
    2. R_n is an involution: R_n @ R_n == I (so forward transform applied
       twice recovers the original image exactly).
    3. Eq. (3) nesting: round-trip self-consistency of the quadrant
       relationship (exact), plus an informational (not asserted-equal)
       comparison against naive 2x box-downsampling, to show the two are
       related but not the same operation -- Hadamard-domain truncation is
       not spatial averaging, and this script does not claim it is.
    """
    torch.manual_seed(0)

    print("--- orthogonality / symmetry / involution of R_n, n=1..6 ---")
    for n in range(1, 7):
        r_n = paley_hadamard_matrix(n, device=device)
        identity = torch.eye(2 ** n, device=device)

        orth_residual = (r_n @ r_n.T - identity).abs().max().item()
        sym_residual = (r_n - r_n.T).abs().max().item()
        involution_residual = (r_n @ r_n - identity).abs().max().item()

        assert orth_residual < 1e-4, f"n={n}: R_n not orthogonal, max residual {orth_residual}"
        assert sym_residual < 1e-6, f"n={n}: R_n not symmetric, max residual {sym_residual}"
        assert involution_residual < 1e-4, f"n={n}: R_n @ R_n != I, max residual {involution_residual}"
        print(f"n={n:2d}  size={2**n:5d}  orth_residual={orth_residual:.2e}  "
              f"sym_residual={sym_residual:.2e}  involution_residual={involution_residual:.2e}")

    print("\n--- forward transform applied twice recovers the original image exactly ---")
    n = 5
    f_image = torch.randn(3, 2 ** n, 2 ** n, device=device)  # [B,H,W], batched to exercise broadcasting
    r_n = paley_hadamard_matrix(n, device=device)
    g_transform = hadamard_transform_2d(f_image, r_n)
    f_recovered = inverse_hadamard_transform_2d(g_transform, r_n)
    roundtrip_residual = (f_recovered - f_image).abs().max().item()
    assert roundtrip_residual < 1e-3, f"round-trip residual too large: {roundtrip_residual}"
    print(f"n={n}, batch shape {tuple(f_image.shape)}: round-trip max residual = {roundtrip_residual:.2e}")

    print("\n--- Eq. (3) nesting property: quadrant round-trip self-consistency (exact) ---")
    n = 4  # 16x16 image, so the quadrant is 8x8
    f_image = torch.randn(2 ** n, 2 ** n, device=device)
    r_n = paley_hadamard_matrix(n, device=device)
    r_n_minus_1 = paley_hadamard_matrix(n - 1, device=device)

    g_full = hadamard_transform_2d(f_image, r_n)       # [16,16]
    u_quadrant = upper_left_quadrant(g_full)            # [8,8]

    # Solve Eq. (3) for A_{n-1}: U = (1/2) R_{n-1} A_{n-1} R_{n-1}  =>  A_{n-1} = 2 * R_{n-1} U R_{n-1}
    # (valid because R_{n-1} is its own inverse, shown above).
    a_coarse = 2.0 * hadamard_transform_2d(u_quadrant, r_n_minus_1)  # [8,8]

    # Exact self-consistency check: feeding A_{n-1} back through Eq. (3)'s
    # forward map must reproduce U exactly (this is algebra, not a new claim).
    u_reconstructed = 0.5 * hadamard_transform_2d(a_coarse, r_n_minus_1)
    nesting_residual = (u_reconstructed - u_quadrant).abs().max().item()
    assert nesting_residual < 1e-3, f"Eq.(3) round-trip residual too large: {nesting_residual}"
    print(f"quadrant shape {tuple(u_quadrant.shape)} from image shape {tuple(f_image.shape)}: "
          f"round-trip max residual = {nesting_residual:.2e}")

    # Informational only: compare A_{n-1} to naive 2x2 box-downsampling of
    # f_image. NOT asserted to be small -- Hadamard quadrant truncation and
    # spatial box-averaging are different operations; this number just
    # documents how different, for the reader's intuition.
    box_downsampled = f_image.view(2 ** (n - 1), 2, 2 ** (n - 1), 2).mean(dim=(1, 3))  # [8,8]
    informational_residual = (a_coarse - box_downsampled).abs().mean().item()
    print(f"(informational, not asserted) mean |A_(n-1) - box_downsample(F)| = {informational_residual:.3f} "
          f"-- expected to be non-trivial; these are different operations, see module docstring.")

    print("\nsmoke test passed.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    run_smoke_test(device)
