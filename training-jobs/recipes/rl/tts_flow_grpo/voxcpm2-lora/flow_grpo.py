"""Flow-GRPO pieces for VoxCPM2's LocDiT flow-matching head.

FlowTTS-GRPO (arXiv:2606.23190) turns the deterministic flow-matching ODE into an
SDE with the same marginals, so each denoising step becomes a Gaussian policy whose
log-prob GRPO can optimize. Only a short window of steps is stochastic; the rest stay
deterministic Euler steps.

Time convention: t runs 1 (noise) -> 0 (data), x_t = (1 - t) * x_0 + t * eps, and the
estimator predicts v = eps - x_0. This is VoxCPM's convention and the original
Flow-GRPO one. (FlowTTS-GRPO flips the sign of t because F5-TTS and CosyVoice
integrate 0 -> 1.)

VoxCPM2 is autoregressive over 4-frame latent patches: for every patch the LMs produce a
conditioning vector `mu`, and the LocDiT denoises the patch given `mu` and the previous
patch `cond`. The LMs stay frozen, so `mu` and `cond` are fixed functions of the sampled
trajectory. The recorder caches them, and training re-runs only the small LocDiT on the
cached rows. It never replays the 2B LM.
"""

import math
import random
from dataclasses import dataclass

import torch


def sde_step_mean_std(x, v, t, t_next, noise_level):
    """Mean and std of one reverse-SDE step from t to t_next (t_next < t).

    x_{t+dt} = x_t + [v + sigma_t^2 / (2t) * (x_t + (1 - t) v)] dt + sigma_t sqrt(-dt) eps
    with sigma_t = a * sqrt(t / (1 - t)) (Flow-GRPO, Eq. 7 of FlowTTS-GRPO in this time
    direction). `t` and `t_next` broadcast against `x`.
    """
    dt = t_next - t
    sigma = noise_level * torch.sqrt(t / (1 - t))
    mean = x + (v + sigma**2 / (2 * t) * (x + (1 - t) * v)) * dt
    std = sigma * torch.sqrt(-dt)
    return mean, std


def gaussian_log_prob(x_next, mean, std):
    """Per-row log-prob, averaged over latent dims as Flow-GRPO does.

    Averaging (not summing) over the 64x4 patch keeps importance ratios close to 1, which
    is why the PPO clip range is ~1e-4 rather than LLM-style 0.2.
    """
    lp = -((x_next - mean) ** 2) / (2 * std**2) - torch.log(std) - 0.5 * math.log(2 * math.pi)
    return lp.flatten(1).mean(1)


def time_grid(n_timesteps, sway_sampling_coef, device, dtype):
    """Same t schedule as voxcpm UnifiedCFM.forward, including its dtype rounding."""
    t_span = torch.linspace(1, 0, n_timesteps + 1, device=device, dtype=dtype)
    return t_span + sway_sampling_coef * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)


@dataclass
class Trajectory:
    """Training rows for one rollout: one row per (patch, stochastic step)."""

    mu: torch.Tensor  # [R, H_mu]   LM conditioning, model dtype
    cond: torch.Tensor  # [R, C, P]   previous patch, model dtype
    x: torch.Tensor  # [R, C, P]   state before the SDE step, fp32
    x_next: torch.Tensor  # [R, C, P]   sampled state after the step, fp32
    t: torch.Tensor  # [R]         fp32 copy of the (model-dtype) t the estimator saw
    t_next: torch.Tensor  # [R]
    logp: torch.Tensor  # [R]         log-prob under the rollout policy (diagnostic)
    num_patches: int

    def to(self, device):
        return Trajectory(
            **{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.__dict__.items()}
        )


class SDERecorder:
    """Drop-in replacement for `UnifiedCFM.forward` that samples with an SDE window.

    Install it with `with recorder.attach(model.feat_decoder): model.generate(...)`. While
    attached, every patch VoxCPM2 generates is denoised with deterministic Euler steps
    except steps [start, start + window) (start drawn from [window_min_start,
    window_max_start] once per rollout). The recorder caches the tensors GRPO needs.

    CFG is skipped (cfg_value must be 1.0): FlowTTS-GRPO found that training without CFG
    makes rewards rise faster, and it halves the estimator calls. Evaluation still uses
    CFG through the original forward.
    """

    def __init__(self, noise_level=0.5, window=2, window_min_start=1, window_max_start=3, seed=0):
        self.noise_level = noise_level
        self.window = window
        self.window_min_start = window_min_start
        self.window_max_start = window_max_start
        self.rng = random.Random(seed)
        self._rows = None
        self._start = None
        self._num_patches = 0

    def attach(self, cfm):
        recorder = self

        class _Attached:
            def __enter__(self):
                cfm.forward = recorder._make_forward(cfm)
                return recorder

            def __exit__(self, *exc):
                del cfm.forward  # fall back to the class method
                return False

        return _Attached()

    def begin(self):
        self._rows = []
        self._num_patches = 0
        self._start = self.rng.randint(self.window_min_start, self.window_max_start)

    def end(self):
        """Stack the cached rows. Call outside inference_mode so the result is autograd-safe."""
        rows, self._rows = self._rows, None
        if not rows:
            return None
        cat = lambda key: torch.cat([r[key] for r in rows]).clone()  # noqa: E731
        return Trajectory(
            mu=cat("mu"),
            cond=cat("cond"),
            x=cat("x"),
            x_next=cat("x_next"),
            t=cat("t"),
            t_next=cat("t_next"),
            logp=cat("logp"),
            num_patches=self._num_patches,
        )

    def _make_forward(self, cfm):
        recorder = self

        def forward(
            mu,
            n_timesteps,
            patch_size,
            cond,
            temperature=1.0,
            cfg_value=1.0,
            sway_sampling_coef=1.0,
            use_cfg_zero_star=True,
        ):
            if cfg_value != 1.0:
                raise ValueError("SDERecorder samples without CFG; call generate(cfg_value=1.0)")
            if recorder._rows is None:
                raise RuntimeError("call recorder.begin() before generating")
            b = mu.shape[0]
            dtype = mu.dtype
            t_span = time_grid(n_timesteps, sway_sampling_coef, mu.device, dtype)
            last = min(recorder._start + recorder.window, n_timesteps)
            if not 1 <= recorder._start < last:
                raise ValueError(f"SDE window [{recorder._start}, {last}) is outside 1..{n_timesteps - 1}")
            zero_init_steps = max(1, int((n_timesteps + 1) * 0.04)) if use_cfg_zero_star else 0
            dt_zero = torch.zeros(b, device=mu.device, dtype=dtype)

            # Keep the ODE state in fp32 so log-probs are exact; the estimator sees model dtype.
            x = torch.randn((b, cfm.in_channels, patch_size), device=mu.device, dtype=torch.float32) * temperature
            for k in range(n_timesteps):
                t, t_next = t_span[k], t_span[k + 1]
                if k < zero_init_steps:
                    v = torch.zeros_like(x)
                else:
                    v = cfm.estimator(x.to(dtype), mu, t.expand(b), cond, dt_zero).float()
                if recorder._start <= k < last:
                    t32, tn32 = t.float(), t_next.float()
                    mean, std = sde_step_mean_std(x, v, t32, tn32, recorder.noise_level)
                    x_next = mean + std * torch.randn_like(x)
                    recorder._rows.append(
                        dict(
                            mu=mu,
                            cond=cond,
                            x=x,
                            x_next=x_next,
                            t=t32.expand(b),
                            t_next=tn32.expand(b),
                            logp=gaussian_log_prob(x_next, mean, std),
                        )
                    )
                else:
                    x_next = x + (t_next.float() - t.float()) * v
                x = x_next
            recorder._num_patches += 1
            return x.to(dtype)

        return forward


def lora_modules(module):
    return [m for m in module.modules() if hasattr(m, "lora_A") and hasattr(m, "scaling")]


class lora_disabled:
    """Run the estimator as the frozen reference policy (LoRA scaling set to 0).

    `set_enabled` edits a buffer in place, so use this only under no_grad and never
    between a grad-tracking forward and its backward.
    """

    def __init__(self, module):
        self.mods = lora_modules(module)

    def __enter__(self):
        for m in self.mods:
            m.set_enabled(False)

    def __exit__(self, *exc):
        for m in self.mods:
            m.set_enabled(True)
        return False


def step_mean(estimator, traj, noise_level, dtype):
    """Re-run the estimator on cached rows and return (mean, std) of each SDE step."""
    b = traj.x.shape[0]
    dt_zero = torch.zeros(b, device=traj.x.device, dtype=dtype)
    v = estimator(traj.x.to(dtype), traj.mu, traj.t.to(dtype), traj.cond, dt_zero).float()
    shape = (-1,) + (1,) * (traj.x.ndim - 1)
    return sde_step_mean_std(traj.x, v, traj.t.view(shape), traj.t_next.view(shape), noise_level)


def concat_trajectories(trajs):
    """Concatenate rollouts into one row batch; also return the row -> rollout index."""
    keys = ["mu", "cond", "x", "x_next", "t", "t_next", "logp"]
    batch = Trajectory(**{k: torch.cat([getattr(tr, k) for tr in trajs]) for k in keys}, num_patches=0)
    owner = torch.cat(
        [torch.full((tr.x.shape[0],), i, dtype=torch.long, device=tr.x.device) for i, tr in enumerate(trajs)]
    )
    return batch, owner


def grpo_loss(logp, old_logp, adv_rows, owner, num_samples, clip_range, kl_rows=None, kl_beta=0.0):
    """Clipped surrogate averaged per rollout, then over rollouts.

    Each rollout gets equal weight however many patches it has, so long or runaway
    generations don't dominate the update. Returns (loss, stats).
    """
    ratio = torch.exp(logp - old_logp)
    unclipped = -adv_rows * ratio
    clipped = -adv_rows * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    per_row = torch.maximum(unclipped, clipped)
    if kl_rows is not None and kl_beta > 0:
        per_row = per_row + kl_beta * kl_rows
    rows_per_sample = torch.bincount(owner, minlength=num_samples).clamp(min=1).to(per_row.dtype)
    per_sample = torch.zeros(num_samples, device=per_row.device, dtype=per_row.dtype)
    per_sample.index_add_(0, owner, per_row / rows_per_sample[owner])
    loss = per_sample.mean()
    with torch.no_grad():
        stats = {
            "ratio_mean": ratio.mean().item(),
            "clip_frac": ((ratio - 1).abs() > clip_range).float().mean().item(),
            "kl": kl_rows.mean().item() if kl_rows is not None else 0.0,
        }
    return loss, stats
