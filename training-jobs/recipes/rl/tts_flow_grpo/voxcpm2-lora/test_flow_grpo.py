"""CPU checks for the GRPO math and the VoxCPM hook. Run: python -m pytest test_flow_grpo.py"""

import random

import numpy as np
import torch

from flow_grpo import (
    SDERecorder,
    concat_trajectories,
    gaussian_log_prob,
    grpo_loss,
    lora_disabled,
    sde_step_mean_std,
    step_mean,
)
from hard_cases import make_hard_case
from rewards import combine_rewards, group_advantages


def test_sde_preserves_marginals():
    """With the exact velocity of x0 ~ N(0, s^2), the SDE must land on variance s^2."""
    s2, n, steps, a = 0.25, 200_000, 400, 0.7
    v_exact = lambda x, t: (t - (1 - t) * s2) / ((1 - t) ** 2 * s2 + t**2) * x  # noqa: E731
    ts = torch.linspace(0.999, 0.0, steps + 1)
    x = torch.randn(n) * torch.sqrt((1 - ts[0]) ** 2 * s2 + ts[0] ** 2)
    for t, tn in zip(ts[:-1], ts[1:]):
        if tn > 0.01:
            mean, std = sde_step_mean_std(x, v_exact(x, t), t, tn, a)
            x = mean + std * torch.randn_like(x)
        else:
            x = x + (tn - t) * v_exact(x, t)
    assert abs(x.var().item() - s2) < 0.01


def test_log_prob_matches_noise():
    mean, std = torch.randn(5, 64, 4), torch.full((5, 1, 1), 0.3)
    eps = torch.randn(5, 64, 4)
    lp = gaussian_log_prob(mean + std * eps, mean, std)
    ref = (-(eps**2) / 2 - torch.log(std) - 0.5 * np.log(2 * np.pi)).flatten(1).mean(1)
    assert torch.allclose(lp, ref, atol=1e-5)


def _tiny_cfm():
    from voxcpm.modules.layers.lora import apply_lora_to_named_linear_modules
    from voxcpm.modules.locdit import CfmConfig, UnifiedCFM, VoxCPMLocDiTV2
    from voxcpm.modules.minicpm4 import MiniCPM4Config

    cfg = MiniCPM4Config(
        bos_token_id=1, eos_token_id=2, hidden_size=64, intermediate_size=128, max_position_embeddings=256,
        num_attention_heads=4, num_hidden_layers=2, num_key_value_heads=2, rms_norm_eps=1e-5,
        rope_scaling={"type": "longrope", "long_factor": [1.0] * 8, "short_factor": [1.0] * 8,
                      "original_max_position_embeddings": 256},
        vocab_size=0, use_mup=False, scale_emb=1.0, dim_model_base=64, scale_depth=1.0, rope_theta=10000.0,
        kv_channels=16,
    )  # fmt: skip
    cfm = UnifiedCFM(in_channels=8, cfm_params=CfmConfig(), estimator=VoxCPMLocDiTV2(cfg, in_channels=8))
    apply_lora_to_named_linear_modules(cfm.estimator, target_submodule_names=["q_proj", "v_proj"], r=4, alpha=8, dropout=0.0)
    return cfm


def test_recorder_matches_voxcpm_euler_when_noise_is_tiny():
    torch.manual_seed(0)
    cfm = _tiny_cfm().eval()
    mu, cond = torch.randn(1, 2 * 64), torch.randn(1, 8, 4)
    torch.manual_seed(1)
    ref = cfm(mu=mu, n_timesteps=10, patch_size=4, cond=cond, cfg_value=1.0)
    rec = SDERecorder(noise_level=1e-7, window=2, window_min_start=2, window_max_start=2)
    rec.begin()
    with rec.attach(cfm), torch.inference_mode():
        torch.manual_seed(1)
        out = cfm(mu=mu, n_timesteps=10, patch_size=4, cond=cond, cfg_value=1.0)
    assert "forward" not in cfm.__dict__  # detached cleanly
    assert torch.allclose(out, ref, atol=1e-4)


def test_recompute_ratio_is_one_and_loss_backprops():
    torch.manual_seed(0)
    cfm = _tiny_cfm().eval()
    rec = SDERecorder(noise_level=0.5, window=2, window_min_start=1, window_max_start=3, seed=3)
    trajs = []
    for _ in range(4):
        rec.begin()
        with rec.attach(cfm), torch.inference_mode():
            cond = torch.zeros(1, 8, 4)
            for _ in range(random.randint(2, 5)):  # a few AR "patches"
                cond = cfm(mu=torch.randn(1, 128), n_timesteps=10, patch_size=4, cond=cond)
        trajs.append(rec.end())
    assert all(t.x.shape[0] == 2 * t.num_patches for t in trajs)

    batch, owner = concat_trajectories(trajs)
    # Reference first, as in train.py: toggling LoRA between a grad forward and its
    # backward would invalidate the saved `scaling` buffer.
    with torch.no_grad(), lora_disabled(cfm.estimator):
        ref_mean, _ = step_mean(cfm.estimator, batch, 0.5, torch.float32)
    mean, std = step_mean(cfm.estimator, batch, 0.5, torch.float32)
    logp = gaussian_log_prob(batch.x_next, mean, std)
    assert torch.allclose(logp, batch.logp, atol=1e-5)  # cached rows reproduce the rollout
    assert torch.allclose(ref_mean, mean, atol=1e-6)  # LoRA B starts at zero

    params = [p for n, p in cfm.named_parameters() if "lora_" in n]
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])[owner]
    kl = ((mean - ref_mean) ** 2 / (2 * std**2)).flatten(1).mean(1)
    loss, stats = grpo_loss(logp, logp.detach(), adv, owner, 4, 1e-4, kl, 0.01)
    loss.backward()
    assert abs(stats["ratio_mean"] - 1) < 1e-6
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


def test_hard_cases():
    rng = random.Random(0)
    text = "The quick brown fox, jumps over the lazy dog."
    lwr, _ = make_hard_case(text, "en", "lwr", rng)
    assert len(lwr.split()) in range(len(text.split()) + 2, len(text.split()) + 5)
    smr, _ = make_hard_case(text, "en", "smr", rng)
    assert len(smr.split()) > len(text.split())
    assert make_hard_case(text, "en", "gsr", rng)[0] == f"{text} {text}"
    # punctuation stays on the last copy only
    out, _ = make_hard_case("fox, jumps", "en", "lwr", random.Random(1))
    assert out.count(",") == 1 and len(out.split()) >= 4
    zh, _ = make_hard_case("今天天气很好。", "zh", "lwr", rng)
    assert len(zh) > len("今天天气很好。") and zh.endswith("。")


def test_reward_combination():
    comps = {"asr": np.array([1.0, 0.5, 1.0, 1.0]), "sim": np.array([0.6, 0.7, 0.8, 0.8]), "mos": np.ones(4)}
    std = {k: v.std() for k, v in comps.items()}
    total = combine_rewards(comps, {"asr": 1.0, "sim": 1.0, "mos": 0.4}, std)
    adv = group_advantages(total, group_size=2)
    assert np.allclose(adv.reshape(2, 2).sum(1), 0, atol=1e-6)
    assert adv[0] > adv[1] and np.allclose(adv[2:], 0)  # identical group -> zero advantage
