"""Pretrained diffusion prior for APD-Net (Zhang et al. 2025, Sec. 3.1).

The paper uses an off-the-shelf, FROZEN, pretrained diffusion model as a
task-agnostic image prior -- "the learned prior remains unchanged" regardless of
imaging setup (Sec. 3.2.1). Citing Dhariwal & Nichol's "Diffusion models beat GANs
on image synthesis" (ref. 48) for the network that the learning-based methods in
this paper are trained on, and following DDIM (ref. 45) for the sampling equations.
This module never trains anything; it only loads pretrained weights and exposes a
frozen `epsilon_theta(x_t, t)`.

Model architecture / checkpoint: loading the public ADM/guided-diffusion
unconditional ImageNet 256x256 checkpoint faithfully requires the EXACT U-Net class
it was saved from (ResBlocks + attention + group norm, ~552M params). We depend on
the official `guided-diffusion` package (https://github.com/openai/guided-diffusion,
MIT license) for that architecture class only -- hand-reimplementing it risks a
silent shape/naming mismatch that would corrupt weight loading without erroring.
This import is LAZY (inside `DiffusionPrior.from_pretrained_adm`) so the rest of
this module -- the schedule/respacing math, and `DiffusionPrior` itself, which
accepts any callable model -- stays importable and locally smoke-testable without
installing that heavy dependency or downloading the ~2.1GB checkpoint.

Noise schedule: the released unconditional checkpoint was trained with the
standard linear beta schedule, T=1000 (`guided_diffusion.script_util
.model_and_diffusion_defaults()`: diffusion_steps=1000, noise_schedule='linear',
beta_1=1e-4, beta_T=0.02). Eqs. (6)-(8) of the paper need alpha_bar_t at whatever
(shorter) inference schedule we run -- we get that by RESPACING: picking
`num_respaced_steps` evenly-spaced indices out of the original 1000 training
timesteps and reusing their alpha_bar values directly (DDIM's standard
acceleration trick; the paper's own T=100-with-N=30-physics-init schedule is this
same technique, just stated in terms of its own re-indexed t=1..T rather than the
underlying 1000-step training grid).

Tensor shapes: images / noisy latents are [B,C,H,W] (C=1 grayscale or 3 RGB,
H=W=256 to match the pretrained checkpoint's native resolution).

Timestep indexing convention (matches the paper's Algorithm 1 exactly): schedule
queries use the paper's own 1-indexed `t`, t=1..T_respaced, with t=T noisiest and
t=1 least noisy of the respaced grid; `t=0` is the special "no noise" case
(alpha_bar_0 := 1 exactly, by definition -- x_0 is clean by construction, never
itself a network input). `DiffusionPrior.alpha_bar(t)` accepts t=0..T_respaced;
`DiffusionPrior.predict_noise(x_t, t)` only accepts t=1..T_respaced (t=0 is never
passed to the network). Internally, paper-t maps to the respaced original-scale
(0..999) model timestep via `respaced_timesteps[t-1]`.
"""

from dataclasses import dataclass
from typing import Callable

import torch


def wrap_rgb_only_model_for_grayscale(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Adapts an RGB-only (in_channels=3, fixed by the checkpoint's own training
    config) noise-prediction network so it can also be called with grayscale
    (C=1) inputs.

    Why this exists: the public `256x256_diffusion_uncond.pt` checkpoint is
    OpenAI's unconditional ImageNet model, trained ONLY on 3-channel RGB -- there
    is no official grayscale variant. The paper itself runs APD-Net on grayscale
    Set5 images (Eq. 1-2) with this same frozen prior, but does not specify how a
    3-channel-only network is applied to 1-channel inputs. This is NOT a value or
    procedure taken from the paper -- it is our own explicitly-flagged
    approximation: replicate the single channel into pseudo-RGB (R=G=B) before
    the frozen network, then average the 3 output channels back down to 1.

    Shapes: x_t [B,1,H,W] -> replicated x_t_rgb [B,3,H,W] -> raw network output
    [B,3,H,W] (plain) or [B,6,H,W] (learn_sigma: predicted-noise and
    predicted-variance halves, each 3-channel) -> averaged back to [B,1,H,W] or
    [B,2,H,W] respectively, so the wrapped callable's output channel count stays
    consistent with `DiffusionPrior.predict_noise`'s generic contract (C or 2C
    relative to the input's C). Any x_t with C != 1 (e.g. the real C=3 color
    mode) is passed through unchanged -- the wrapping only triggers for C=1.

    Consequence for reproduction claims: averaging the 3 channel-wise noise
    predictions is an approximation, not mathematically equivalent to a
    genuinely-grayscale-trained network's output -- treat any grayscale-mode
    PSNR/SSIM numbers as indicative of this adapted pipeline, not a claim that
    matches a grayscale-specific prior.
    """

    def wrapped_model(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        num_channels = x_t.shape[-3]
        if num_channels != 1:
            return model(x_t, t)

        x_t_rgb = x_t.repeat(1, 3, 1, 1)               # [B,1,H,W] -> [B,3,H,W], R=G=B
        raw_output_rgb = model(x_t_rgb, t)             # [B,3,H,W] or [B,6,H,W] (learn_sigma)
        if raw_output_rgb.shape[-3] == 2 * 3:
            noise_rgb, variance_rgb = raw_output_rgb.chunk(2, dim=-3)      # each [B,3,H,W]
            noise = noise_rgb.mean(dim=-3, keepdim=True)                  # [B,3,H,W] -> [B,1,H,W]
            variance = variance_rgb.mean(dim=-3, keepdim=True)            # [B,3,H,W] -> [B,1,H,W]
            return torch.cat([noise, variance], dim=-3)                   # [B,2,H,W]
        return raw_output_rgb.mean(dim=-3, keepdim=True)                  # [B,3,H,W] -> [B,1,H,W]

    return wrapped_model


def linear_beta_schedule(num_steps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """The original (full-length) training schedule the public ADM checkpoint
    used. Returns betas, shape [num_steps]."""
    return torch.linspace(beta_start, beta_end, num_steps)


def alphas_cumprod_from_betas(betas: torch.Tensor) -> torch.Tensor:
    """alpha_bar_t = prod_{s<=t}(1-beta_s), Eq. (6)'s alpha_bar. Shape [num_steps]."""
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0)


def respace_timesteps(original_num_steps: int, num_respaced_steps: int) -> torch.Tensor:
    """Pick `num_respaced_steps` evenly-spaced original timestep indices out of
    [0, original_num_steps). local step index `k` (0=noisiest .. last=cleanest in
    our usage below) maps to `respaced_timesteps[k]`, the ORIGINAL schedule index
    whose alpha_bar/model-embedding we reuse for that local step.

    Returns: int64 tensor, shape [num_respaced_steps], strictly increasing.
    """
    assert 1 <= num_respaced_steps <= original_num_steps
    return torch.linspace(0, original_num_steps - 1, steps=num_respaced_steps).round().long()


@dataclass
class DiffusionPrior:
    """Frozen pretrained noise predictor + respaced DDIM schedule.

    `model` is any callable `(x_t [B,C,H,W], t [B] int64 original-scale) ->
    predicted noise or (predicted noise, predicted variance) concatenated on the
    channel axis [B,C,H,W] or [B,2C,H,W]` -- this lets local smoke tests pass in a
    tiny stub instead of the real 552M-param network (see run_smoke_test).
    """

    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    alpha_bar_respaced: torch.Tensor      # [num_respaced_steps], paper-t=1 at index 0, paper-t=T at index -1
    respaced_timesteps: torch.Tensor      # [num_respaced_steps], original-scale (0..999) model timestep for paper-t=index+1

    @property
    def num_steps(self) -> int:
        return self.alpha_bar_respaced.shape[0]

    def alpha_bar(self, t: int) -> torch.Tensor:
        """alpha_bar_t for Eqs. (6)-(8), using the paper's own 1-indexed t
        (t=0..num_steps; t=0 is the special clean/no-noise case, alpha_bar_0:=1).
        Returns a 0-dim tensor on the schedule's device."""
        if t == 0:
            return torch.ones((), device=self.alpha_bar_respaced.device, dtype=self.alpha_bar_respaced.dtype)
        assert 1 <= t <= self.num_steps, f"t must be in [0,{self.num_steps}], got {t}"
        return self.alpha_bar_respaced[t - 1]

    def predict_noise(self, x_t: torch.Tensor, t: int) -> torch.Tensor:
        """epsilon_theta(x_t, t) of Eq. (8), t in [1, num_steps] (paper-t; never
        called at t=0, which is a schedule-only special case -- see
        `alpha_bar`). x_t: [B,C,H,W]. Returns predicted noise, shape [B,C,H,W]
        (matches x_t's channel count exactly).

        The real ADM checkpoint is trained with `learn_sigma=True`: its raw output
        is [B,2C,H,W] (predicted noise concatenated with a predicted-variance
        interpolation coefficient on the channel axis). Eq. (8) only uses the
        noise term, so we split and discard the variance half when present;
        a stub model that already outputs [B,C,H,W] is returned unchanged.
        """
        assert 1 <= t <= self.num_steps, f"t must be in [1,{self.num_steps}], got {t}"
        batch_size = x_t.shape[0]
        num_channels = x_t.shape[-3]
        original_t = self.respaced_timesteps[t - 1].to(x_t.device)
        t_batch = original_t.expand(batch_size)                     # [B], same original-scale t for the whole batch

        raw_output = self.model(x_t, t_batch)                       # [B,C,H,W] or [B,2C,H,W]
        if raw_output.shape[-3] == 2 * num_channels:
            predicted_noise, _predicted_variance = raw_output.chunk(2, dim=-3)
        else:
            predicted_noise = raw_output
        assert predicted_noise.shape == x_t.shape, (
            f"predicted noise shape {tuple(predicted_noise.shape)} != x_t shape {tuple(x_t.shape)}"
        )
        return predicted_noise

    @classmethod
    def from_pretrained_adm(
        cls,
        checkpoint_path: str,
        device: torch.device,
        image_size: int = 256,
        num_respaced_steps: int = 100,
    ) -> "DiffusionPrior":
        """Colab-only factory: loads the real guided-diffusion ADM U-Net +
        public checkpoint. Requires the `guided_diffusion` package importable
        (the Colab notebook clones openai/guided-diffusion and adds it to
        sys.path directly -- NOT via `pip install`, which installs that
        repo's metadata but zero actual .py files, a verified upstream
        packaging bug) and the checkpoint file downloaded/cached to Drive --
        both are set up by the Colab notebook, not here. NOT run locally (552M
        params, ~2.1GB checkpoint) -- see CLAUDE.md's Colab execution policy.
        """
        from guided_diffusion.script_util import (  # lazy import, see module docstring
            NUM_CLASSES,
            model_and_diffusion_defaults,
            create_model_and_diffusion,
        )

        # These exact values (beyond model_and_diffusion_defaults()'s own
        # defaults) are the official training config for this specific
        # checkpoint (OpenAI's 256x256_diffusion_uncond.pt), per
        # guided-diffusion's own README model-flags for that checkpoint.
        # num_head_channels and resblock_updown in particular change the
        # U-Net's actual module structure (attention head splitting and
        # how up/downsampling is wired into the ResBlocks) -- getting these
        # wrong produces a state_dict key/shape mismatch on load_state_dict,
        # not a silent error.
        defaults = model_and_diffusion_defaults()
        defaults.update(
            image_size=image_size,
            num_channels=256,
            num_res_blocks=2,
            attention_resolutions="32,16,8",
            class_cond=False,
            learn_sigma=True,
            diffusion_steps=1000,
            noise_schedule="linear",
            num_head_channels=64,
            resblock_updown=True,
            use_scale_shift_norm=True,  # already model_and_diffusion_defaults()'s own default; set explicitly for clarity
            use_fp16=False,  # we run inference in fp32; this flag only affects an opt-in .convert_to_fp16() call we never make, not the checkpoint's parameter shapes
        )
        model, _diffusion = create_model_and_diffusion(**defaults)
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device).eval().requires_grad_(False)

        betas = linear_beta_schedule(num_steps=1000)
        alphas_cumprod = alphas_cumprod_from_betas(betas)
        respaced_timesteps = respace_timesteps(original_num_steps=1000, num_respaced_steps=num_respaced_steps)
        alpha_bar_respaced = alphas_cumprod[respaced_timesteps].to(device)

        # This checkpoint is RGB-only (in_channels=3); grayscale (C=1) inputs
        # need the pseudo-RGB replicate/average adapter -- see
        # wrap_rgb_only_model_for_grayscale's docstring for the explicit,
        # flagged deviation this introduces relative to the paper.
        model_fn = wrap_rgb_only_model_for_grayscale(model)

        return cls(model=model_fn, alpha_bar_respaced=alpha_bar_respaced, respaced_timesteps=respaced_timesteps.to(device))


def run_smoke_test(device: torch.device):
    """Lightweight local verification (tiny tensors, CPU-safe, no real pretrained
    weights involved):
    1. Schedule sanity: betas increasing, alpha_bar strictly decreasing, in (0,1].
    2. Respacing: respaced_timesteps strictly increasing, within range, hits the
       original schedule's first/last index at the endpoints.
    3. DiffusionPrior.predict_noise shape-correctness against a tiny stub model,
       for BOTH the plain [B,C,H,W] output case and the learn_sigma [B,2C,H,W]
       case (verifying the variance-channel split).
    """
    torch.manual_seed(0)

    print("--- schedule sanity ---")
    betas = linear_beta_schedule(num_steps=1000)
    alpha_bar = alphas_cumprod_from_betas(betas)
    assert (betas[1:] > betas[:-1]).all(), "betas should increase (schedule is linear)"
    assert (alpha_bar[1:] < alpha_bar[:-1]).all(), "alpha_bar must strictly decrease"
    assert (alpha_bar > 0).all() and (alpha_bar <= 1).all(), "alpha_bar must be in (0,1]"
    print(f"betas[0]={betas[0].item():.2e} betas[-1]={betas[-1].item():.2e} "
          f"alpha_bar[0]={alpha_bar[0].item():.6f} alpha_bar[-1]={alpha_bar[-1].item():.2e}")

    print("\n--- respacing ---")
    for num_respaced_steps in (30, 100, 1000):
        respaced = respace_timesteps(original_num_steps=1000, num_respaced_steps=num_respaced_steps)
        assert respaced.shape[0] == num_respaced_steps
        assert (respaced[1:] > respaced[:-1]).all(), "respaced timesteps must be strictly increasing"
        assert respaced[0].item() == 0 and respaced[-1].item() == 999, "respacing should hit both endpoints"
        print(f"num_respaced_steps={num_respaced_steps}: endpoints OK, strictly increasing OK")

    print("\n--- DiffusionPrior.predict_noise shapes ---")
    num_respaced_steps = 10
    respaced_timesteps = respace_timesteps(1000, num_respaced_steps).to(device)
    alpha_bar_respaced = alpha_bar[respaced_timesteps].to(device)

    batch_size, channels, height, width = 2, 3, 16, 16

    def stub_model_plain(x_t, t):
        assert t.shape == (batch_size,)
        return torch.zeros_like(x_t)  # predicts zero noise, [B,C,H,W]

    def stub_model_learn_sigma(x_t, t):
        assert t.shape == (batch_size,)
        return torch.zeros(batch_size, 2 * channels, height, width, device=x_t.device, dtype=x_t.dtype)

    x_t = torch.randn(batch_size, channels, height, width, device=device)

    prior_plain = DiffusionPrior(model=stub_model_plain, alpha_bar_respaced=alpha_bar_respaced, respaced_timesteps=respaced_timesteps)
    noise_plain = prior_plain.predict_noise(x_t, t=3)
    assert noise_plain.shape == x_t.shape
    print(f"plain [B,C,H,W] stub: predict_noise shape {tuple(noise_plain.shape)} OK")

    prior_learn_sigma = DiffusionPrior(model=stub_model_learn_sigma, alpha_bar_respaced=alpha_bar_respaced, respaced_timesteps=respaced_timesteps)
    noise_split = prior_learn_sigma.predict_noise(x_t, t=3)
    assert noise_split.shape == x_t.shape, "learn_sigma output must be split down to [B,C,H,W]"
    print(f"learn_sigma [B,2C,H,W] stub: predict_noise shape {tuple(noise_split.shape)} OK (variance half discarded)")

    print("\n--- wrap_rgb_only_model_for_grayscale: adapts a fixed-3-channel stub to C=1 input ---")

    def rgb_only_stub_plain(x_t, t):
        assert x_t.shape[-3] == 3, f"stub only accepts 3-channel input, got {x_t.shape[-3]}"
        return x_t * 2.0  # deterministic, channel-dependent-free function for an easy mean check

    def rgb_only_stub_learn_sigma(x_t, t):
        assert x_t.shape[-3] == 3, f"stub only accepts 3-channel input, got {x_t.shape[-3]}"
        return torch.cat([x_t * 2.0, x_t * 3.0], dim=-3)  # [B,6,H,W]: noise half, variance half

    grayscale_x_t = torch.randn(2, 1, 8, 8, device=device)

    wrapped_plain = wrap_rgb_only_model_for_grayscale(rgb_only_stub_plain)
    output_plain = wrapped_plain(grayscale_x_t, torch.zeros(2, dtype=torch.long, device=device))
    assert output_plain.shape == grayscale_x_t.shape, "plain wrapped output must stay C=1"
    expected_plain = grayscale_x_t * 2.0  # R=G=B replicated input -> stub doubles each -> mean of 3 identical values is unchanged
    assert torch.allclose(output_plain, expected_plain, atol=1e-6), "replicate+average round-trip must be exact when all 3 channels are identical"
    print(f"plain stub: wrapped output shape {tuple(output_plain.shape)} OK, round-trip exact")

    wrapped_learn_sigma = wrap_rgb_only_model_for_grayscale(rgb_only_stub_learn_sigma)
    output_learn_sigma = wrapped_learn_sigma(grayscale_x_t, torch.zeros(2, dtype=torch.long, device=device))
    assert output_learn_sigma.shape == (2, 2, 8, 8), "learn_sigma wrapped output must be [B,2,H,W] for C=1 input"
    expected_noise, expected_variance = grayscale_x_t * 2.0, grayscale_x_t * 3.0
    assert torch.allclose(output_learn_sigma[:, 0:1], expected_noise, atol=1e-6)
    assert torch.allclose(output_learn_sigma[:, 1:2], expected_variance, atol=1e-6)
    print(f"learn_sigma stub: wrapped output shape {tuple(output_learn_sigma.shape)} OK, noise/variance halves both exact")

    color_x_t = torch.randn(2, 3, 8, 8, device=device)
    passthrough_output = wrapped_plain(color_x_t, torch.zeros(2, dtype=torch.long, device=device))
    assert torch.equal(passthrough_output, rgb_only_stub_plain(color_x_t, None)), "C=3 input must pass through unmodified, not be re-wrapped"
    print("C=3 input bypasses the grayscale adapter unchanged, as expected")

    print("\n--- paper's 1-indexed t convention: t=0 is the special clean case ---")
    assert prior_plain.alpha_bar(0).item() == 1.0, "alpha_bar_0 must be exactly 1 (clean/no-noise case)"
    assert torch.equal(prior_plain.alpha_bar(1), alpha_bar_respaced[0]), "t=1 must map to respaced index 0"
    assert torch.equal(prior_plain.alpha_bar(num_respaced_steps), alpha_bar_respaced[-1]), "t=T must map to the last respaced index"
    print("alpha_bar(0)=1 and t=1..T map to respaced_timesteps[0..T-1] as expected")

    print("\nsmoke test passed.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    run_smoke_test(device)
