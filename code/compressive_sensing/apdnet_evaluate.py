"""Evaluation and visualization for APD-Net reconstructions: PSNR/SSIM metrics
(Table 1's reported numbers) and qualitative image grids (Fig. 4(a)-style),
plus a plain-text results table for parameter sweeps -- consistent with
CLAUDE.md's requirement that every exercise include a qualitative
results-visualization step, not only scalar metrics.

No new reconstruction math lives here; this module only scores/display results
produced by `apdnet_reconstruction.reconstruct` and `apdnet_baselines.*`.
"""

import os

import torch
import torch.nn.functional as F


def psnr(prediction: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """Peak signal-to-noise ratio, per-sample. prediction/target: [B,C,H,W],
    assumed in [0, max_val]. Returns [B] (dB)."""
    assert prediction.shape == target.shape, f"shape mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}"
    mse = (prediction - target).pow(2).flatten(start_dim=1).mean(dim=1)  # [B]
    mse = mse.clamp_min(1e-12)  # avoid log(0) for a numerically-exact match
    return 10.0 * torch.log10(torch.as_tensor(max_val, dtype=mse.dtype, device=mse.device) ** 2 / mse)


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    """Separable 2D Gaussian window, depthwise-conv-ready: shape [C,1,window_size,window_size]."""
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    gaussian_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gaussian_1d = gaussian_1d / gaussian_1d.sum()
    window_2d = gaussian_1d.unsqueeze(1) @ gaussian_1d.unsqueeze(0)  # [window_size, window_size]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    max_val: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Structural similarity (Wang et al. 2004), single-scale, Gaussian window,
    per-sample. prediction/target: [B,C,H,W]. Returns [B] (averaged over
    channel and spatial position)."""
    assert prediction.shape == target.shape, f"shape mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}"
    batch_size, channels, height, width = prediction.shape
    window = _gaussian_window(window_size, sigma, channels, prediction.device, prediction.dtype)
    pad = window_size // 2

    mu_p = F.conv2d(prediction, window, padding=pad, groups=channels)
    mu_t = F.conv2d(target, window, padding=pad, groups=channels)
    mu_p_sq, mu_t_sq, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t

    sigma_p_sq = F.conv2d(prediction * prediction, window, padding=pad, groups=channels) - mu_p_sq
    sigma_t_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu_t_sq
    sigma_pt = F.conv2d(prediction * target, window, padding=pad, groups=channels) - mu_pt

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    ssim_map = ((2 * mu_pt + c1) * (2 * sigma_pt + c2)) / ((mu_p_sq + mu_t_sq + c1) * (sigma_p_sq + sigma_t_sq + c2))
    return ssim_map.flatten(start_dim=1).mean(dim=1)  # [B]


def format_results_table(rows: list[dict], columns: list[str] | None = None) -> str:
    """Plain-text results table (no pandas dependency), e.g. for a parameter
    sweep: rows=[{"method": "APD-Net", "sampling_ratio": 0.01, "psnr": 20.48,
    "ssim": 0.566}, ...]. columns: which keys to show, in order (defaults to
    the first row's keys)."""
    if not rows:
        return "(no results)"
    columns = columns or list(rows[0].keys())
    widths = [max(len(col), *(len(f"{row.get(col, ''):.4g}" if isinstance(row.get(col), float) else str(row.get(col, ""))) for row in rows)) for col in columns]

    def format_cell(value, width):
        text = f"{value:.4g}" if isinstance(value, float) else str(value)
        return text.ljust(width)

    header = " | ".join(col.ljust(width) for col, width in zip(columns, widths))
    separator = "-+-".join("-" * width for width in widths)
    body_lines = [
        " | ".join(format_cell(row.get(col, ""), width) for col, width in zip(columns, widths))
        for row in rows
    ]
    return "\n".join([header, separator, *body_lines])


def visualize_reconstructions(
    images_by_method: dict[str, torch.Tensor],
    column_labels: list[str],
    save_path: str | None = None,
):
    """Qualitative grid, rows=methods, cols=column_labels (e.g. one column per
    sampling rate or per test image) -- mirroring Fig. 4(a)'s layout.

    images_by_method: ordered dict method_name -> tensor [num_columns, C, H, W]
    (values assumed already clamped/clampable to [0,1] for display; C=1
    grayscale shown with a gray colormap, C=3 shown as RGB).

    Returns the matplotlib Figure. If save_path is given, also saves it there
    (so Colab can `plt.show()` or save to a persistent Drive path, consistent
    with CLAUDE.md's results-visualization requirement).
    """
    import matplotlib.pyplot as plt

    method_names = list(images_by_method.keys())
    num_rows = len(method_names)
    num_cols = len(column_labels)
    for name, images in images_by_method.items():
        assert images.shape[0] == num_cols, (
            f"method '{name}' has {images.shape[0]} images but {num_cols} column_labels were given"
        )

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(2.2 * num_cols, 2.2 * num_rows), squeeze=False)
    for row_index, method_name in enumerate(method_names):
        images = images_by_method[method_name].detach().cpu().clamp(0.0, 1.0)
        for col_index in range(num_cols):
            axis = axes[row_index][col_index]
            image = images[col_index]  # [C,H,W]
            if image.shape[0] == 1:
                axis.imshow(image.squeeze(0).numpy(), cmap="gray", vmin=0.0, vmax=1.0)
            else:
                axis.imshow(image.permute(1, 2, 0).numpy())
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(column_labels[col_index], fontsize=10)
            if col_index == 0:
                axis.set_ylabel(method_name, fontsize=10)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


def run_smoke_test(device: torch.device):
    """Lightweight local verification (tiny tensors, CPU-safe):
    1. PSNR of an image against itself is very high (>100dB, our clamp-based
       numerically-exact-match sentinel) and decreases monotonically as noise
       is added.
    2. SSIM of an image against itself is ~1.0 and decreases monotonically as
       noise is added.
    3. format_results_table renders without error and contains every method name.
    4. visualize_reconstructions builds a grid figure of the right shape and
       saves it to a temp file (uses the non-interactive 'Agg' backend so this
       runs headless).
    """
    torch.manual_seed(0)

    print("--- PSNR / SSIM: self-match is near-perfect, degrades monotonically with noise ---")
    batch_size, channels, height, width = 2, 1, 32, 32
    clean = torch.rand(batch_size, channels, height, width, device=device)

    psnr_self = psnr(clean, clean)
    ssim_self = ssim(clean, clean)
    assert (psnr_self > 100).all(), f"PSNR of identical images should be very high, got {psnr_self}"
    assert torch.allclose(ssim_self, torch.ones_like(ssim_self), atol=1e-4), f"SSIM of identical images should be ~1, got {ssim_self}"
    print(f"PSNR(self)={psnr_self.tolist()}, SSIM(self)={ssim_self.tolist()}")

    previous_psnr, previous_ssim = psnr_self, ssim_self
    for noise_std in (0.05, 0.2, 0.5):
        noisy = (clean + noise_std * torch.randn_like(clean)).clamp(0.0, 1.0)
        current_psnr = psnr(noisy, clean)
        current_ssim = ssim(noisy, clean)
        assert (current_psnr < previous_psnr).all(), f"PSNR should decrease as noise increases (std={noise_std})"
        assert (current_ssim < previous_ssim).all(), f"SSIM should decrease as noise increases (std={noise_std})"
        previous_psnr, previous_ssim = current_psnr, current_ssim
        print(f"noise_std={noise_std}: PSNR={current_psnr.tolist()}, SSIM={current_ssim.tolist()}")

    print("\n--- format_results_table ---")
    rows = [
        {"method": "pseudo_inverse", "sampling_ratio": 0.01, "psnr": 14.2, "ssim": 0.31},
        {"method": "APD-Net", "sampling_ratio": 0.01, "psnr": 20.48, "ssim": 0.566},
    ]
    table_text = format_results_table(rows)
    assert "pseudo_inverse" in table_text and "APD-Net" in table_text
    print(table_text)

    print("\n--- visualize_reconstructions ---")
    import tempfile

    num_columns = 3
    images_by_method = {
        "Ground Truth": torch.rand(num_columns, 1, 16, 16, device=device),
        "Pseudo-inverse": torch.rand(num_columns, 1, 16, 16, device=device),
        "APD-Net (ours)": torch.rand(num_columns, 1, 16, 16, device=device),
    }
    column_labels = ["1%", "2%", "3%"]
    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = os.path.join(tmp_dir, "grid.png")
        figure = visualize_reconstructions(images_by_method, column_labels, save_path=save_path)
        assert os.path.exists(save_path), "expected the figure to be saved to save_path"
        assert len(figure.axes) == len(images_by_method) * num_columns
        import matplotlib.pyplot as plt
        plt.close(figure)
    print(f"figure with {len(images_by_method)}x{num_columns} grid saved and verified")

    print("\nsmoke test passed.")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")  # headless-safe for local/CI smoke testing
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    run_smoke_test(device)
