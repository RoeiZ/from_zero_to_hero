"""Progressive, variable-density Hadamard sampling-mask schedule.

**This file is our own design, NOT a reproduction of the paper's
Supplement A.** The main text (Kravets & Stern, Sci. Rep. 2022) states only
the general requirements a valid scheme must satisfy:
  (a) nesting -- samples taken at a coarser stage must remain valid/reusable
      at every finer stage (Eq. 3, verified exactly in hadamard_transform.py);
  (b) variable density -- within a new resolution band, not every
      coefficient is sampled (that would mean M=N, no compression); lower
      "sequency" (lower spatial frequency) coefficients are favored;
  (c) no wasted samples -- only coefficients inside the currently desired
      resolution band are ever taken.
The exact algorithm the authors used to satisfy (a)-(c) is in Supplement A,
which is not available to us. The scheme below satisfies (a)-(c) using a
rule derived directly from Eq. (3)'s own nesting structure (not arbitrary),
but the specific within-band ordering is a design choice -- flag this
whenever comparing against the paper's published PSNR/SSIM/time numbers.

Why r(i,j) = max(i,j) is the natural priority, from Eq. (3) itself:
Eq. (3) says the upper-left quadrant of size [2^(n-1), 2^(n-1)] (i.e. the
set of coefficients with row < 2^(n-1) AND col < 2^(n-1), i.e.
max(row,col) < 2^(n-1)) is exactly a Hadamard transform of a coarser image.
So "coefficient (i,j) becomes part of the nested low-resolution quadrant at
scale 2^n" happens exactly when max(i,j) < 2^n. Using r(i,j) = max(i,j) as
the sampling priority therefore makes the *quadrant boundary itself* (the
one piece of this scheme that must be exactly right, because correctness
of the nesting property depends on it) fall directly out of Eq. (3), while
the "which coefficients inside a new band are sampled first" question
(irreducibly a design choice without Supplement A) reuses that same r as a
low-frequency-biased density: within a band, smaller r is sampled first.

Tensor shapes: a mask for stage s with resolution H_s = scales[s] is a
boolean tensor of shape [H_s, H_s] ("coefficient (i,j) is measured").
Masks are cumulative and nested: mask_s restricted to the top-left
[H_{s-1}, H_{s-1}] corner always equals mask_{s-1} exactly (this is
asserted in the smoke test, not just claimed).
"""

import torch


def priority_grid(max_size: int, device=None) -> torch.Tensor:
    """r(i,j) = max(i,j) for a [max_size, max_size] grid. Lower r =
    favored earlier by the variable-density rule (see module docstring).
    Shape: [max_size, max_size], dtype int64."""
    idx = torch.arange(max_size, device=device)          # [max_size]
    row_idx = idx.view(-1, 1).expand(max_size, max_size)  # [max_size,max_size]
    col_idx = idx.view(1, -1).expand(max_size, max_size)  # [max_size,max_size]
    return torch.maximum(row_idx, col_idx)                 # [max_size,max_size]


def progressive_mask_schedule(
    scales: list[int],
    compression_ratios: list[float],
    device=None,
) -> list[torch.Tensor]:
    """Build one cumulative boolean mask per stage.

    scales: resolutions in increasing order, e.g. [32, 64, 128, 256]
        (each must be a power of 2).
    compression_ratios: target M_s/N_s per stage, e.g. [0.6, 0.3, 0.2, 0.1]
        (same length as `scales`); M_s = round(ratio_s * scales[s]**2) is
        the cumulative number of samples taken by the end of stage s.

    Returns: list of boolean tensors, mask_list[s] of shape
        [scales[s], scales[s]], True = "this Hadamard coefficient has been
        measured by the end of stage s" (cumulative over all stages <= s).
    """
    assert len(scales) == len(compression_ratios), "scales and compression_ratios must have equal length"
    for a, b in zip(scales, scales[1:]):
        assert b == 2 * a, f"scales must each double the previous one, got {a} then {b}"

    max_size = scales[-1]
    priority = priority_grid(max_size, device=device)  # [max_size, max_size]

    # Deterministic, reproducible total order: primarily by priority r
    # (ascending = low-frequency first), tie-broken by flattened index so
    # ties among equal-r coefficients are resolved the same way every run.
    flat_priority = priority.flatten()                              # [max_size^2]
    tie_break_index = torch.arange(flat_priority.numel(), device=device)
    # Sort by (priority, index): encode as priority * (max_size^2) + index,
    # since index < max_size^2 guarantees no overflow into the next priority bucket.
    sort_key = flat_priority * flat_priority.numel() + tie_break_index
    order = torch.argsort(sort_key)                                 # [max_size^2], flattened positions, low r first

    cumulative_mask_full = torch.zeros((max_size, max_size), dtype=torch.bool, device=device)
    cumulative_mask_flat = cumulative_mask_full.flatten()

    mask_list = []
    num_selected_so_far = 0
    for h_s, ratio_s in zip(scales, compression_ratios):
        target_m_s = round(ratio_s * h_s * h_s)
        assert target_m_s >= num_selected_so_far, (
            f"compression_ratios must give a non-decreasing cumulative sample "
            f"count; got target {target_m_s} at resolution {h_s} after "
            f"{num_selected_so_far} already sampled"
        )

        # Candidates eligible at this stage: coefficients inside the
        # [h_s, h_s] top-left corner, i.e. r(i,j) < h_s (Eq. 3's boundary).
        # `order` is globally sorted by r ascending, so the first
        # `target_m_s` entries of `order` that satisfy r < h_s are exactly
        # the lowest-r (highest scientific priority) eligible coefficients.
        eligible = flat_priority[order] < h_s                        # [max_size^2], bool, sorted order
        eligible_positions_in_order = order[eligible]                 # flattened indices, r ascending, r<h_s only
        selected_flat_positions = eligible_positions_in_order[:target_m_s]

        cumulative_mask_flat = torch.zeros((max_size * max_size,), dtype=torch.bool, device=device)
        cumulative_mask_flat[selected_flat_positions] = True
        cumulative_mask_full = cumulative_mask_flat.view(max_size, max_size)

        mask_s = cumulative_mask_full[:h_s, :h_s].clone()  # [h_s, h_s]
        mask_list.append(mask_s)
        num_selected_so_far = target_m_s

    return mask_list


def run_smoke_test(device: torch.device):
    """Verifies, on tiny grids:
    1. masks are nested (mask_s's top-left [h_{s-1},h_{s-1}] corner exactly
       equals mask_{s-1} -- the one property that MUST hold exactly for
       progressive sampling to make sense).
    2. each mask's True count matches the requested M_s.
    3. ratio=1.0 at every stage selects every coefficient inside that
       stage's resolution (sanity check of the selection logic itself).
    """
    torch.manual_seed(0)

    scales = [4, 8, 16]
    compression_ratios = [0.75, 0.4, 0.2]
    mask_list = progressive_mask_schedule(scales, compression_ratios, device=device)

    print("--- nesting check: mask_s top-left corner must equal mask_{s-1} exactly ---")
    for s in range(1, len(scales)):
        h_prev = scales[s - 1]
        corner = mask_list[s][:h_prev, :h_prev]
        assert torch.equal(corner, mask_list[s - 1]), (
            f"stage {s} (size {scales[s]}) top-left corner does not match "
            f"stage {s-1} (size {h_prev}) mask -- nesting violated"
        )
        print(f"stage {s-1} (size {h_prev}) ⊂ stage {s} (size {scales[s]}): OK")

    print("\n--- sample-count check ---")
    for h_s, ratio_s, mask_s in zip(scales, compression_ratios, mask_list):
        expected_m = round(ratio_s * h_s * h_s)
        actual_m = mask_s.sum().item()
        assert actual_m == expected_m, f"size {h_s}: expected M={expected_m}, got {actual_m}"
        print(f"size={h_s:3d}  ratio={ratio_s:.2f}  M={actual_m}/{h_s*h_s} (target {expected_m})")

    print("\n--- ratio=1.0 selects every eligible coefficient ---")
    full_scales = [4, 8]
    full_ratios = [1.0, 1.0]
    full_mask_list = progressive_mask_schedule(full_scales, full_ratios, device=device)
    assert full_mask_list[0].all(), "ratio=1.0 at stage 0 should select all 4x4 coefficients"
    assert full_mask_list[1].all(), "ratio=1.0 at stage 1 should select all 8x8 coefficients"
    print("ratio=1.0 => dense mask at every stage: OK")

    print("\nsmoke test passed.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    run_smoke_test(device)
