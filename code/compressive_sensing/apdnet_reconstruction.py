"""APD-Net reconstruction algorithm (Zhang et al. 2025, Sec. 3, Algorithm 1).

This is the paper's core contribution: alternating optimization between a frozen
pretrained diffusion prior (`apdnet_diffusion_prior.DiffusionPrior`) and a physics
measurement-consistency projection (`apdnet_forward_model.py`), exploiting the
orthogonal-Hadamard structural fact (A-dagger = A.T) proven in that module's smoke
test.

Algorithm 1, reproduced from the paper (using its own symbols/equation numbers):
    x_N ~ N(A+y, sqrt(1-alpha_bar_{N-1}) I)                                   # physics-based init
    for t = N, ..., 1:
        x_{0|t}     = (1/sqrt(alpha_bar_t)) [x_t - sqrt(1-alpha_bar_t) eps_theta(x_t,t)]  # Eq.8
        x_hat_{0|t} = x_{0|t} - beta * A+ (A x_{0|t} - y)                     # Eq.9
        x_{t-1}     = sqrt(alpha_bar_{t-1}) x_hat_{0|t} + sqrt(1-alpha_bar_{t-1}) eps_theta(x_t,t)  # Eq.7
    return x_0
(The paper's printed loop header literally reads "while t=T,...,1", which is
inconsistent with its own x_N initialization one line above -- we implement the
sensible reading, looping t=N,...,1; this is a resolved apparent typo in the
paper's pseudocode, not a deviation from its stated intent.)

Pixel-value domain mismatch (NOT stated in the paper, a necessary implementation
choice for using the public pretrained checkpoint correctly): the physics layer
(A, A+ in apdnet_forward_model.py) models real sensor intensities, so y, the
pseudo-inverse, and the final reconstruction are all naturally [0,1]-valued
pixels. The pretrained ADM checkpoint (apdnet_diffusion_prior.py), however, was
trained with images rescaled to [-1,1] (the standard guided-diffusion/DDPM
convention) -- its forward-noising schedule only drives x_T to a clean N(0,I) if
x_0 is roughly zero-mean, full-amplitude data, which [0,1] images are not (they
are strictly positive, mean~0.5). Feeding [0,1]-valued images straight into
eps_theta would be an out-of-distribution input relative to training, so `reconstruct`
below runs the Eq.7/8 diffusion recursion entirely in the network's native [-1,1]
domain, converting to/from the physical [0,1] domain only at the two places that
touch real pixel values: the Eq.9 projection (which must apply A/A+ to actual
[0,1] intensities) and the final returned reconstruction.

`APDNetConfig` exposes every knob the project plan calls for comparing "flavours"
without re-loading the frozen diffusion model: sampling_ratio, num_iterations (N),
beta, which modulation-pattern ordering (reusing apdnet_forward_model's cake_cutting
/walsh/random), expanded-Bayer gamma (None = grayscale), measurement noise level,
how often the physics projection is applied, and whether physics-based
initialization is used at all (physics_init=False reproduces the paper's own
"diffusion-only" ablation baseline, Fig. 1(a)/5(a-b)). `beta` has no published
numeric value in the paper (Sec 3.2.1 only states it is "the hyper-parameter to
balance... the physics prior and the learned prior") -- our default below is a
placeholder for qualitative tuning, NOT a value taken from the paper.

Tensor-shape convention: images are always [B, C, H, W] with H==W==2**n; C=1 for
grayscale, C=3 for the expanded-Bayer color mode. The frozen `DiffusionPrior`
(see apdnet_diffusion_prior.py) is passed in already-loaded -- `reconstruct` never
loads or reloads model weights, so sweeping many `APDNetConfig`s in a loop never
repeats that expensive step.
"""

import time
from dataclasses import dataclass

import torch

from apdnet_diffusion_prior import DiffusionPrior
from apdnet_forward_model import (
    apply_expanded_bayer,
    build_expanded_bayer_channel_index,
    forward_measurement,
    measure_image,
    pseudo_inverse_image,
    pseudo_inverse_reconstruction,
    scatter_expanded_bayer_adjoint,
    select_coefficient_mask,
)
from hadamard_transform import paley_hadamard_matrix


@dataclass
class APDNetConfig:
    sampling_ratio: float
    num_iterations: int = 30          # N in Algorithm 1; paper's headline result uses N=30 (1/3 of T=100)
    beta: float = 1.0                 # Eq.9's balance hyper-parameter; NOT a value from the paper (undocumented there)
    pattern_order: str = "cake_cutting"   # "cake_cutting" | "walsh" | "random", see apdnet_forward_model.py
    bayer_gamma: int | None = None    # None = grayscale; int = expanded-Bayer color SPI, Eq.(3)'s gamma
    noise_level: float = 0.0          # measurement noise std added to y once, at measurement time (Sec 4.4)
    project_every_k_steps: int = 1    # paper applies Eq.9 every iteration (k=1); k>1 is an ablation knob
    physics_init: bool = True         # False reproduces the paper's "diffusion-only" ablation (Fig.1a/5a-b)


def reconstruct(
    prior: DiffusionPrior,
    image: torch.Tensor,
    config: APDNetConfig,
    generator: torch.Generator | None = None,
    verbose: bool = False,
) -> dict:
    """Runs Algorithm 1 end-to-end for a batch of ground-truth images.

    image: [B,C,H,W], C=1 for grayscale or C=3 for expanded-Bayer color (must
    match config.bayer_gamma is None vs not-None). H==W==2**n.

    verbose: if True, print one line per reverse-diffusion step (step
    index/N, current t, elapsed time) -- each step is a full forward pass
    through the 552M-param frozen prior, which can take seconds on GPU or
    much longer on CPU, so a long sweep otherwise produces no output at all
    until it finishes (see CLAUDE.md's Progress Reporting rule). Default
    False so smoke tests and other programmatic callers stay silent.

    Returns a dict: {"reconstruction": x_0 [B,C,H,W], "pseudo_inverse" [B,C,H,W]
    (the Eq.9-style A+y, i.e. what Fig.4(b)'s "Pseudo-inverse" row visualizes),
    "measurements" [B,M], "coefficient_mask" [H,W] bool}.
    """
    assert image.dim() == 4, f"expected [B,C,H,W], got shape {tuple(image.shape)}"
    batch_size, channels, height, width = image.shape
    assert height == width, f"expected a square image, got H={height}, W={width}"
    n = round(torch.log2(torch.tensor(float(height))).item())
    assert 2 ** n == height, f"side length {height} is not a power of 2"

    color_mode = config.bayer_gamma is not None
    assert channels == (3 if color_mode else 1), (
        f"image has {channels} channels but config.bayer_gamma="
        f"{config.bayer_gamma} implies {'color (3ch)' if color_mode else 'grayscale (1ch)'}"
    )
    channel_index = (
        build_expanded_bayer_channel_index(height, width, config.bayer_gamma, device=image.device)
        if color_mode else None
    )

    hadamard_matrix = paley_hadamard_matrix(n, device=image.device, dtype=image.dtype)
    coefficient_mask = select_coefficient_mask(
        n, config.sampling_ratio, ordering=config.pattern_order, device=image.device, generator=generator
    )

    measurements = measure_image(image, coefficient_mask, hadamard_matrix, channel_index)  # [B,M]
    if config.noise_level > 0.0:
        measurements = measurements + config.noise_level * torch.randn(
            measurements.shape, device=measurements.device, dtype=measurements.dtype, generator=generator
        )

    pseudo_inverse_estimate = pseudo_inverse_image(measurements, coefficient_mask, hadamard_matrix, channel_index)  # [B,C,H,W]

    assert 1 <= config.num_iterations <= prior.num_steps, (
        f"num_iterations (N={config.num_iterations}) must be in [1, prior.num_steps={prior.num_steps}]"
    )

    if config.physics_init:
        # pseudo_inverse_estimate is a physical [0,1] pixel estimate (A+y); eps_theta
        # expects the network's native [-1,1] domain, so convert the *mean* we
        # initialize around before adding diffusion-schedule noise, matching how a
        # clean x_0 in [-1,1] would be noised to this same alpha_bar (Eq.6).
        pseudo_inverse_zspace = 2.0 * pseudo_inverse_estimate - 1.0  # [0,1] -> [-1,1]
        init_std = torch.sqrt(1.0 - prior.alpha_bar(config.num_iterations - 1))
        x_t = pseudo_inverse_zspace + init_std * torch.randn(
            image.shape, device=image.device, dtype=image.dtype, generator=generator
        )
    else:
        # Pure noise is the same object in both domains (zero-mean, no pixel content
        # to rescale), so no conversion is needed here.
        x_t = torch.randn(image.shape, device=image.device, dtype=image.dtype, generator=generator)

    start_time = time.time()
    for step_index, t in enumerate(range(config.num_iterations, 0, -1)):
        if verbose:
            print(f"    step {step_index + 1}/{config.num_iterations} (t={t}), "
                  f"x_t range=[{x_t.min().item():.3f}, {x_t.max().item():.3f}], "
                  f"elapsed {time.time() - start_time:.1f}s", flush=True)
        alpha_bar_t = prior.alpha_bar(t)
        predicted_noise = prior.predict_noise(x_t, t)                                    # eps_theta(x_t,t), x_t in [-1,1]
        x0_given_t = (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)  # Eq.8, still [-1,1]

        apply_projection = (step_index % config.project_every_k_steps == 0)
        if apply_projection:
            # A/A+ (measure_image/pseudo_inverse_image) model the real sensor and
            # must act on physical [0,1] pixel intensities, so convert the diffusion
            # estimate into that domain only for this projection, then convert the
            # corrected estimate back to [-1,1] before resuming the diffusion recursion.
            x0_given_t_pixel = (x0_given_t + 1.0) / 2.0                                 # [-1,1] -> [0,1]
            measured_from_estimate = measure_image(x0_given_t_pixel, coefficient_mask, hadamard_matrix, channel_index)
            correction_pixel = pseudo_inverse_image(
                measured_from_estimate - measurements, coefficient_mask, hadamard_matrix, channel_index
            )
            x0_hat_pixel = x0_given_t_pixel - config.beta * correction_pixel            # Eq.9, in pixel domain
            x0_hat = 2.0 * x0_hat_pixel - 1.0                                           # [0,1] -> [-1,1]
        else:
            x0_hat = x0_given_t

        if verbose:
            # x0_given_t/x0_hat are expected to stay roughly within [-1,1] (the diffusion
            # prior's native domain) -- a range growing far beyond that over iterations
            # indicates the unprojected (model-filled) subspace is drifting/diverging,
            # which the final single clamp-to-[0,1] in the caller would otherwise hide.
            print(f"        x0_given_t range=[{x0_given_t.min().item():.3f}, {x0_given_t.max().item():.3f}], "
                  f"x0_hat range=[{x0_hat.min().item():.3f}, {x0_hat.max().item():.3f}]", flush=True)

        alpha_bar_prev = prior.alpha_bar(t - 1)                                          # t-1=0 -> alpha_bar=1 (clean)
        x_t = torch.sqrt(alpha_bar_prev) * x0_hat + torch.sqrt(1.0 - alpha_bar_prev) * predicted_noise  # Eq.7, [-1,1]

    if verbose:
        print(f"    reconstruct() finished {config.num_iterations} steps in {time.time() - start_time:.1f}s", flush=True)

    reconstruction_pixel = (x_t + 1.0) / 2.0  # == x_0 after t=1 (alpha_bar_0=1 makes Eq.7 exact); back to [0,1] for
                                               # display/PSNR/SSIM, which (like `image`/`pseudo_inverse`) are pixel-domain
    return {
        "reconstruction": reconstruction_pixel,
        "pseudo_inverse": pseudo_inverse_estimate,
        "measurements": measurements,
        "coefficient_mask": coefficient_mask,
    }


def run_smoke_test(device: torch.device):
    """Lightweight local verification (tiny tensors, CPU-safe, no real pretrained
    weights). Core idea: build an "oracle" epsilon stub that is DEFINED to make
    Eq.8's x_{0|t} equal the exact pseudo-inverse reconstruction at every single
    iteration, regardless of x_t's actual value. Since apdnet_forward_model.py's
    own smoke test already proves A @ pseudo_inverse reproduces y exactly, the
    projection term (A x_{0|t} - y) in Eq.9 must then be EXACTLY zero at every
    iteration -- so this is a real integration check (correct wiring between the
    forward model, the schedule's t=0 edge case, and the loop), not just a shape
    check:
    1. Grayscale: x0_hat == x0_given_t == pseudo_inverse at every projected step,
       for both physics_init on/off and project_every_k_steps in {1,2}.
    2. Color (bayer_gamma=2): same property, using the composed eBayer operator.
    3. Final returned reconstruction has the right shape/dtype/device in both modes.
    """
    torch.manual_seed(0)

    from apdnet_diffusion_prior import alphas_cumprod_from_betas, linear_beta_schedule, respace_timesteps

    num_total_steps = 1000
    num_respaced_steps = 6
    betas = linear_beta_schedule(num_steps=num_total_steps)
    alphas_cumprod = alphas_cumprod_from_betas(betas)
    respaced_timesteps = respace_timesteps(num_total_steps, num_respaced_steps).to(device)
    alpha_bar_respaced = alphas_cumprod[respaced_timesteps].to(device)

    def make_oracle_prior(pseudo_inverse_image: torch.Tensor) -> DiffusionPrior:
        """Returns a DiffusionPrior whose stub model always makes Eq.8's
        x_{0|t} equal `pseudo_inverse_image` (a physical [0,1] pixel estimate)
        exactly, by solving Eq.8's formula backwards for the epsilon that would
        produce it. `reconstruct` now treats x_{0|t} as living in the diffusion
        prior's native [-1,1] domain (see module docstring), so the oracle's
        target must be the [-1,1] representation of `pseudo_inverse_image`, not
        the raw [0,1] pixel values -- `reconstruct`'s own [-1,1]->[0,1] conversion
        at the projection step and final return then recovers exactly
        `pseudo_inverse_image` again, which is what the residual checks below
        compare against."""

        pseudo_inverse_zspace = 2.0 * pseudo_inverse_image - 1.0  # [0,1] -> [-1,1]

        def oracle_model(x_t, t_batch):
            original_t = t_batch[0].item()
            local_index = (respaced_timesteps == original_t).nonzero(as_tuple=True)[0].item()
            alpha_bar_t = alpha_bar_respaced[local_index]
            # Solve Eq.8 for eps given the desired x0_given_t == pseudo_inverse_zspace:
            #   x0 = (x_t - sqrt(1-a)*eps) / sqrt(a)  =>  eps = (x_t - sqrt(a)*x0) / sqrt(1-a)
            return (x_t - torch.sqrt(alpha_bar_t) * pseudo_inverse_zspace) / torch.sqrt(1.0 - alpha_bar_t)

        return DiffusionPrior(model=oracle_model, alpha_bar_respaced=alpha_bar_respaced, respaced_timesteps=respaced_timesteps)

    print("--- grayscale: projection is an exact no-op when the estimate already satisfies the measurements ---")
    n = 4  # 16x16
    batch_size = 2
    image = torch.rand(batch_size, 1, 2 ** n, 2 ** n, device=device)
    for physics_init in (True, False):
        for project_every_k_steps in (1, 2):
            config = APDNetConfig(
                sampling_ratio=0.3, num_iterations=num_respaced_steps, beta=1.0,
                pattern_order="cake_cutting", bayer_gamma=None,
                project_every_k_steps=project_every_k_steps, physics_init=physics_init,
            )
            mask = select_coefficient_mask(n, config.sampling_ratio, ordering=config.pattern_order, device=device)
            hadamard_matrix = paley_hadamard_matrix(n, device=device)
            y = forward_measurement(image.squeeze(-3), mask, hadamard_matrix)
            pseudo_inverse_image = pseudo_inverse_reconstruction(y, mask, hadamard_matrix).unsqueeze(-3)

            prior = make_oracle_prior(pseudo_inverse_image)
            result = reconstruct(prior, image, config)
            assert result["reconstruction"].shape == image.shape
            # With an oracle that always hits the measurement-consistent estimate,
            # the final output must equal that estimate exactly (Eq.7's last step,
            # t=1->0, has alpha_bar_0=1, so x_0 = x_hat_{0|1} = pseudo_inverse_image exactly).
            residual = (result["reconstruction"] - pseudo_inverse_image).abs().max().item()
            assert residual < 1e-4, (
                f"physics_init={physics_init} k={project_every_k_steps}: expected exact "
                f"convergence to the measurement-consistent estimate, residual={residual}"
            )
            print(f"physics_init={physics_init} project_every_k_steps={project_every_k_steps}: "
                  f"final residual vs pseudo-inverse = {residual:.2e}")

    print("\n--- color (bayer_gamma=2): same no-op property through the composed eBayer operator ---")
    n = 4
    batch_size = 2
    rgb_image = torch.rand(batch_size, 3, 2 ** n, 2 ** n, device=device)
    config = APDNetConfig(
        sampling_ratio=0.4, num_iterations=num_respaced_steps, beta=1.0,
        pattern_order="cake_cutting", bayer_gamma=2, physics_init=True,
    )
    channel_index = build_expanded_bayer_channel_index(2 ** n, 2 ** n, config.bayer_gamma, device=device)
    mask = select_coefficient_mask(n, config.sampling_ratio, ordering=config.pattern_order, device=device)
    hadamard_matrix = paley_hadamard_matrix(n, device=device)
    raw = apply_expanded_bayer(rgb_image, channel_index)
    y = forward_measurement(raw, mask, hadamard_matrix)
    raw_recon = pseudo_inverse_reconstruction(y, mask, hadamard_matrix)
    pseudo_inverse_image = scatter_expanded_bayer_adjoint(raw_recon, channel_index)

    prior = make_oracle_prior(pseudo_inverse_image)
    result = reconstruct(prior, rgb_image, config)
    assert result["reconstruction"].shape == rgb_image.shape
    residual = (result["reconstruction"] - pseudo_inverse_image).abs().max().item()
    assert residual < 1e-4, f"color mode: expected exact convergence, residual={residual}"
    print(f"color mode final residual vs eBayer pseudo-inverse = {residual:.2e}")

    print("\nsmoke test passed.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    run_smoke_test(device)
