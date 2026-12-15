"""FlowTTS-GRPO for VoxCPM2: online GRPO on the LocDiT flow-matching head.

One iteration:
  1. Rollouts. Each rank draws `prompts_per_gpu` prompts and generates `group_size`
     samples per prompt. Sampling uses no CFG and an SDE window inside each patch's
     denoising loop (flow_grpo.SDERecorder).
  2. Rewards. ASR (1 - WER), speaker SIM, and DNSMOS for each sample. Groups whose
     rewards don't vary are redrawn. Each component is divided by its global-batch std,
     then the components are summed with weights (1, 1, 0.4) and group-normalized into
     advantages.
  3. Updates. `num_updates` clipped-surrogate minibatch steps on the LocDiT LoRA,
     re-running only the LocDiT on cached rows. The LMs stay frozen, plus a KL to the
     LoRA-disabled reference.

Launch with torchrun (see run.sh). Checkpoints are VoxCPM-format LoRA folders that load
with `VoxCPM.from_pretrained("openbmb/VoxCPM2", lora_weights_path=...)`.
"""

import argparse
import collections
import json
import os
import random
import time
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.distributed as dist
import torchaudio.functional as AF
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

from flow_grpo import SDERecorder, concat_trajectories, gaussian_log_prob, grpo_loss, lora_disabled, step_mean
from rewards import REWARD_KEYS, SR, TTSRewards, combine_rewards, group_advantages


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=os.environ.get("INIT_MODEL_PATH", "openbmb/VoxCPM2"))
    ap.add_argument("--train_jsonl", default="data/train.jsonl")
    ap.add_argument("--dev_jsonls", nargs="*", default=["data/dev_easy.jsonl", "data/dev_hard.jsonl"])
    ap.add_argument("--output_dir", default=os.environ.get("BT_CHECKPOINT_DIR", "output"))
    ap.add_argument("--resume", default=None, help="checkpoint folder written by this script")
    # Rollouts
    ap.add_argument("--num_iters", type=int, default=600)
    ap.add_argument("--prompts_per_gpu", type=int, default=4)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--inference_timesteps", type=int, default=10, help="VoxCPM2 default")
    ap.add_argument("--noise_level", type=float, default=0.5, help="paper: 0.1 oscillated, 0.5 chosen")
    ap.add_argument("--sde_window", type=int, default=2)
    ap.add_argument("--window_min_start", type=int, default=1)
    ap.add_argument("--window_max_start", type=int, default=3)
    ap.add_argument("--hard_replay_prob", type=float, default=0.0, help="chance to redraw a prompt the policy failed on")
    ap.add_argument("--hard_replay_wer", type=float, default=0.15, help="group-mean WER that sends a prompt to replay")
    # Rewards
    ap.add_argument("--w_asr", type=float, default=1.0)
    ap.add_argument("--w_sim", type=float, default=1.0)
    ap.add_argument("--w_mos", type=float, default=0.4, help="paper: 1.0 hurt SIM, 0.2 barely moved DNSMOS")
    ap.add_argument(
        "--asr_gate", type=float, default=0.5, help="zero SIM/MOS rewards above this WER (<= 0 disables)"
    )
    ap.add_argument("--whisper_model", default="openai/whisper-large-v3", help="must be multilingual")
    # Optimization
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_decay_steps", type=int, default=10000, help="linear decay to 0 over this many optimizer steps")
    ap.add_argument("--num_updates", type=int, default=8, help="minibatch optimizer steps per iteration")
    ap.add_argument("--clip_range", type=float, default=1e-3, help="ratios are per-dim means; see README")
    ap.add_argument("--adv_clip", type=float, default=5.0)
    ap.add_argument("--kl_beta", type=float, default=0.01)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    # Eval / checkpoints
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--num_eval", type=int, default=100, help="rows per dev set")
    ap.add_argument("--eval_cfg", type=float, default=2.0, help="VoxCPM2 inference default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT"))
    args = ap.parse_args()
    assert args.prompts_per_gpu * args.group_size >= args.num_updates, "need >= 1 rollout per minibatch"
    return args


# --------------------------------------------------------------------------- #
# Distributed helpers
# --------------------------------------------------------------------------- #
def init_dist():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    return rank, world


def gather(obj, world):
    if world == 1:
        return [obj]
    out = [None] * world
    dist.all_gather_object(out, obj)
    return out


def all_reduce_grads(params, world):
    if world == 1:
        return
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad)
            p.grad /= world


# --------------------------------------------------------------------------- #
# Model / data
# --------------------------------------------------------------------------- #
def load_policy(args):
    lora_cfg = LoRAConfig(
        enable_lm=False,
        enable_dit=True,
        enable_proj=False,
        r=args.lora_r,
        alpha=args.lora_alpha,
        target_modules_dit=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    path = args.model_path if os.path.isdir(args.model_path) else snapshot_download(args.model_path)
    model = VoxCPM2Model.from_local(path, optimize=False, training=True, lora_config=lora_cfg, device="cuda")
    model = model.to("cuda").eval()
    if args.resume:
        model.load_lora_weights(args.resume)
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in params:
        p.requires_grad_(True)
    return model, lora_cfg, params


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class PromptSampler:
    """Shuffled pass over train rows, plus optional replay of failed (hard) prompts."""

    def __init__(self, rows, rank, world, seed, replay_prob):
        self.rows = rows[rank::world]
        self.rng = random.Random(seed + rank)
        self.replay = collections.deque(maxlen=2000)
        self.replay_prob = replay_prob
        self.order, self.pos = [], 0

    def next(self):
        if self.replay and self.rng.random() < self.replay_prob:
            return self.replay[self.rng.randrange(len(self.replay))], True
        if self.pos >= len(self.order):
            self.order = list(range(len(self.rows)))
            self.rng.shuffle(self.order)
            self.pos = 0
        self.pos += 1
        return self.rows[self.order[self.pos - 1]], False


_prompt_cache = {}


def load_16k(path):
    if path not in _prompt_cache:
        _prompt_cache[path] = librosa.load(path, sr=SR, mono=True)[0]
    return _prompt_cache[path]


def to_16k(audio, sr):
    wav = audio.squeeze().float()
    return AF.resample(wav, sr, SR).clamp(-1, 1).numpy()


def synthesize(model, row, timesteps, cfg, seed=None):
    if seed is not None:  # voxcpm 2.0.3's generate() has no seed argument
        torch.manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        audio = model.generate(
            target_text=row["target_text"],
            prompt_text=row["prompt_text"],
            prompt_wav_path=row["prompt_wav"],
            inference_timesteps=timesteps,
            cfg_value=cfg,
            retry_badcase=False,  # bad cases are what the ASR reward should see
        )
    return to_16k(audio, model.sample_rate)


# --------------------------------------------------------------------------- #
# Phases
# --------------------------------------------------------------------------- #
def collect_rollouts(model, recorder, sampler, scorer, args):
    """Return up to prompts_per_gpu groups with non-degenerate rewards."""
    groups, attempts = [], 0
    while len(groups) < args.prompts_per_gpu:
        attempts += 1
        row, replayed = sampler.next()
        trajs, wavs = [], []
        for _ in range(args.group_size):
            recorder.begin()
            with recorder.attach(model.feat_decoder):
                wavs.append(synthesize(model, row, args.inference_timesteps, cfg=1.0))
            trajs.append(recorder.end())
        n = args.group_size
        comps = scorer.score(wavs, [row["target_text"]] * n, [row["lang"]] * n, [load_16k(row["prompt_wav"])] * n)
        if args.hard_replay_prob > 0 and not replayed and comps["wer"].mean() > args.hard_replay_wer:
            sampler.replay.append(row)
        degenerate = all(np.std(comps[k]) < 1e-6 for k in REWARD_KEYS)
        # Redraw degenerate groups (paper: drop std == 0 and refill), but give up after
        # 3x attempts so every rank still finishes with the same number of groups.
        if degenerate and attempts < 3 * args.prompts_per_gpu:
            continue
        groups.append({"row": row, "trajs": trajs, "comps": comps})
    return groups, attempts


def compute_advantages(groups, args, world):
    weights = {"asr": args.w_asr, "sim": args.w_sim, "mos": args.w_mos}
    local = {k: np.concatenate([g["comps"][k] for g in groups]) for k in REWARD_KEYS}
    if args.asr_gate > 0:
        # A looping, unintelligible sample can still sound clean and on-voice, and with the
        # paper's additive reward that can outscore a correct one. Gate quality on intelligibility.
        bad = np.concatenate([g["comps"]["wer"] for g in groups]) > args.asr_gate
        local["sim"] = np.where(bad, 0.0, local["sim"])
        local["mos"] = np.where(bad, 0.0, local["mos"])
    every = gather(local, world)
    global_std = {k: float(np.concatenate([e[k] for e in every]).std()) for k in REWARD_KEYS}
    total = combine_rewards(local, weights, global_std)
    adv = np.clip(group_advantages(total, args.group_size), -args.adv_clip, args.adv_clip)
    stats = {f"reward/{k}": float(np.concatenate([e[k] for e in every]).mean()) for k in REWARD_KEYS}
    stats.update({f"reward_std/{k}": v for k, v in global_std.items()})
    stats["reward/gated_frac"] = float(np.mean(gather(float(np.mean(bad)) if args.asr_gate > 0 else 0.0, world)))
    stats["reward/wer"] = float(np.concatenate(gather(np.concatenate([g["comps"]["wer"] for g in groups]), world)).mean())
    return adv, stats


def train_on_rollouts(model, groups, adv, params, optimizer, scheduler, args, world):
    est = model.feat_decoder.estimator
    dtype = torch.bfloat16
    trajs = [t.to("cuda") for g in groups for t in g["trajs"]]
    adv = torch.tensor(adv, dtype=torch.float32, device="cuda")

    # Old log-probs and reference means, recomputed with the same batched kernels the
    # update uses so the first ratio is exactly 1 (bf16 rollouts drift by ~1e-5).
    old_logp, ref_mean, drift = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        for tr in trajs:
            mean, std = step_mean(est, tr, args.noise_level, dtype)
            lp = gaussian_log_prob(tr.x_next, mean, std)
            old_logp.append(lp)
            drift.append((lp - tr.logp).abs().mean())
            with lora_disabled(est):
                ref_mean.append(step_mean(est, tr, args.noise_level, dtype)[0])

    order = list(range(len(trajs)))
    random.shuffle(order)
    chunks = [order[i :: args.num_updates] for i in range(args.num_updates)]
    agg = collections.defaultdict(list)
    for chunk in chunks:
        batch, owner = concat_trajectories([trajs[i] for i in chunk])
        b_old = torch.cat([old_logp[i] for i in chunk])
        b_ref = torch.cat([ref_mean[i] for i in chunk])
        b_adv = adv[torch.tensor(chunk, device="cuda")][owner]
        with torch.autocast("cuda", dtype=dtype):
            mean, std = step_mean(est, batch, args.noise_level, dtype)
        logp = gaussian_log_prob(batch.x_next, mean, std)
        kl_rows = ((mean - b_ref) ** 2 / (2 * std**2)).flatten(1).mean(1)
        loss, st = grpo_loss(logp, b_old, b_adv, owner, len(chunk), args.clip_range, kl_rows, args.kl_beta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        all_reduce_grads(params, world)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        agg["loss"].append(loss.item())
        agg["grad_norm"].append(grad_norm.item())
        for k, v in st.items():
            agg[k].append(v)
    out = {f"train/{k}": float(np.mean(v)) for k, v in agg.items()}
    out["train/logp_drift"] = float(torch.stack(drift).mean())
    out["train/rows"] = sum(t.x.shape[0] for t in trajs)
    out["train/lr"] = scheduler.get_last_lr()[0]
    return out


@torch.no_grad()
def evaluate(model, scorer, dev_sets, args, rank, world):
    """Inference-time setting: CFG on, deterministic ODE, fixed seeds, held-out WavLM SIM."""
    out = {}
    for name, rows in dev_sets.items():
        mine = list(enumerate(rows))[rank::world]
        res = {k: [] for k in ("wer", "sim", "sim_eval", "mos", "p808")}
        for i, row in mine:
            wav = synthesize(model, row, args.inference_timesteps, cfg=args.eval_cfg, seed=1234 + i)
            c = scorer.score([wav], [row["target_text"]], [row["lang"]], [load_16k(row["prompt_wav"])], with_eval=True)
            for k in res:
                res[k].append(float(c[k][0]))
        merged = collections.defaultdict(list)
        for part in gather(res, world):
            for k, v in part.items():
                merged[k].extend(v)
        for k, v in merged.items():
            out[f"eval_{name}/{k}"] = float(np.mean(v))
    return out


def save_checkpoint(model, lora_cfg, optimizer, scheduler, it, args):
    folder = Path(args.output_dir) / f"step_{it:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if "lora_" in k}
    save_file(state, folder / "lora_weights.safetensors")
    with open(folder / "lora_config.json", "w") as f:
        json.dump({"base_model": args.model_path, "lora_config": lora_cfg.model_dump()}, f, indent=2)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "iter": it}, folder / "trainer_state.pt")
    print(f"saved {folder}", flush=True)


def main():
    args = parse_args()
    rank, world = init_dist()
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    is_main = rank == 0

    model, lora_cfg, params = load_policy(args)
    if is_main:
        print(f"trainable LoRA params: {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)
    scorer = TTSRewards("cuda", args.whisper_model, with_eval_sim=True)
    recorder = SDERecorder(
        args.noise_level, args.sde_window, args.window_min_start, args.window_max_start, seed=args.seed + rank
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1.0 - step / args.lr_decay_steps)
    )
    start = 0
    if args.resume and (Path(args.resume) / "trainer_state.pt").exists():
        st = torch.load(Path(args.resume) / "trainer_state.pt", map_location="cuda")
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start = st["iter"] + 1

    sampler = PromptSampler(read_jsonl(args.train_jsonl), rank, world, args.seed, args.hard_replay_prob)
    dev_sets = {Path(p).stem: read_jsonl(p)[: args.num_eval] for p in args.dev_jsonls if Path(p).exists()}

    wandb = None
    if is_main and args.wandb_project:
        import wandb

        wandb.init(project=args.wandb_project, config=vars(args))
    metrics_path = Path(args.output_dir) / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    for it in range(start, args.num_iters + 1):
        log = {"iter": it}
        if dev_sets and it % args.eval_every == 0:
            t0 = time.time()
            log.update(evaluate(model, scorer, dev_sets, args, rank, world))
            log["time/eval"] = time.time() - t0
        if it == args.num_iters:  # final eval + save, no rollouts
            if is_main:
                print(json.dumps(log), flush=True)
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(log) + "\n")
                if wandb:
                    wandb.log(log, step=it)
                save_checkpoint(model, lora_cfg, optimizer, scheduler, it, args)
            break

        t0 = time.time()
        groups, attempts = collect_rollouts(model, recorder, sampler, scorer, args)
        log["time/rollout"] = time.time() - t0
        log["rollout/attempts"] = float(np.mean(gather(attempts, world)))
        log["rollout/patches"] = float(np.mean([t.num_patches for g in groups for t in g["trajs"]]))

        adv, reward_stats = compute_advantages(groups, args, world)
        log.update(reward_stats)
        t0 = time.time()
        log.update(train_on_rollouts(model, groups, adv, params, optimizer, scheduler, args, world))
        log["time/train"] = time.time() - t0

        if is_main:
            print(json.dumps(log), flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps(log) + "\n")
            if wandb:
                wandb.log(log, step=it)
            if it > 0 and it % args.save_every == 0:
                save_checkpoint(model, lora_cfg, optimizer, scheduler, it, args)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
