# TTS GRPO with multi-objective rewards and hard-case injection

This recipe implements [FlowTTS-GRPO](https://arxiv.org/abs/2606.23190) (Wang et al., Interspeech 2026) for [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2). FlowTTS-GRPO is online GRPO for flow-matching TTS. Its reward is a weighted mix of intelligibility (ASR), speaker similarity, and DNSMOS quality, and its training data includes synthesized "hard" texts built around repetition. It also covers which parts of the method carry over to [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) and which don't.

| Directory | What it is |
| --- | --- |
| [`voxcpm2-lora/`](voxcpm2-lora) | A runnable training job: LoRA on VoxCPM2's LocDiT flow-matching head, one 8×H100 node, `truss train push config.py`. |

## The paper in one screen

FlowTTS-GRPO applies the [Flow-GRPO](https://arxiv.org/abs/2505.05470) idea to TTS. A flow-matching decoder samples by integrating a deterministic ODE, which gives no per-step probabilities to optimize. Rewriting the ODE as an SDE with the same marginals makes every denoising step a Gaussian, and GRPO can optimize Gaussian log-probs. On top of that, the paper reports four findings:

1. **Weighted rewards beat probabilistic ones.** Assigning each prompt a single random reward oscillated early in training. Summing all rewards, each divided by its batch std, rose faster and more steadily. The weights were λ<sub>ASR</sub> = λ<sub>SIM</sub> = 1.0 and λ<sub>DNSMOS</sub> = 0.4. At 1.0, DNSMOS crowded out similarity gains; at 0.2 it barely moved.
2. **Skip CFG during RL.** Rollouts and updates without classifier-free guidance made rewards rise faster. Evaluation still uses CFG.
3. **Inject hard cases.** The paper synthesized 20k repetition-heavy texts and mixed them with 40k normal ones:
   - **LWR (Local Word Repetition):** one word repeated 3–5 times.
   - **SMR (Sparse Multi-word Repetition):** 2–3 words, each repeated 2–3 times.
   - **GSR (Global Sentence Repetition):** the whole sentence said twice.

   This sped up ASR-reward growth on F5-TTS but did little for CosyVoice 3, whose LM fixes the content.
4. **RL on the flow-matching part only** (LoRA r=32, α=64, about 10M params) still improved audio detail. Only 2 SDE steps per trajectory are optimized: a window starting at step 1–3 of 10 for CosyVoice 3, with noise level a = 0.5. The other steps stay deterministic ODE steps.

Selected Seed-TTS-Eval results, baseline → FlowTTS-GRPO (SS2 is the reward's speaker model; SS1 is a separate WavLM verifier):

| Model / set | WER/CER ↓ | SS1 ↑ | DNSMOS P.835 ↑ |
| --- | --- | --- | --- |
| CosyVoice 3, test-en | 2.42 → 2.49 | 0.701 → 0.743 | 3.23 → 3.46 |
| CosyVoice 3, test-hard | 7.32 → 7.08 | 0.757 → 0.792 | 3.39 → 3.56 |
| F5-TTS, test-en | 1.88 → 1.73 | 0.677 → 0.705 | 3.15 → 3.41 |
| F5-TTS, test-hard | 9.00 → 7.86 | 0.730 → 0.741 | 3.30 → 3.56 |

## Does it apply to VoxCPM2 and Qwen3-TTS?

| | VoxCPM2 | Qwen3-TTS (released checkpoints) |
| --- | --- | --- |
| Where acoustics are generated | **LocDiT, a flow-matching DiT** that denoises each 4-frame latent patch (10 Euler steps by default) | Codebook LM plus a multi-token-prediction head over 16 RVQ codebooks, decoded by a **causal ConvNet** (12 Hz tokenizer) |
| ODE → SDE (the paper's core) | **Applies directly.** It uses the same rectified-flow parameterization and the same t: 1 → 0 direction as Flow-GRPO. | **Doesn't apply.** There's no ODE to convert. The 25 Hz variant has a DiT flow-matching detokenizer, but only the `Qwen3-TTS-12Hz-*` models and `Qwen3-TTS-Tokenizer-12Hz` are on Hugging Face. |
| Skip CFG during RL | Applies: VoxCPM2 runs CFG 2.0 at inference, so skipping it also halves rollout DiT cost | N/A (no CFG) |
| Weighted, std-normalized ASR + SIM + MOS reward | Applies | Applies: token-level GRPO/GSPO on the talker's logits, same reward |
| Hard-case injection | Applies, and likely matters more than for CosyVoice 3 (see below) | Applies: repetition and omission are the documented long-form failure modes of codec-LM TTS |

**VoxCPM2 is a strong fit.** Its LocDiT is a flow-matching head of the same kind FlowTTS-GRPO trains in CosyVoice 3 and F5-TTS, and both of the paper's practical tricks (no CFG, a short SDE window) fit its sampler. One structural difference changes the expected outcome. CosyVoice 3's flow model runs after a frozen LM has already chosen the speech tokens, so RL there could improve timbre and quality but not content (its WER stayed flat). VoxCPM2 is patch-autoregressive: each LocDiT output is fed back through the frozen LMs to condition the next patch. Tuning the LocDiT can therefore move intelligibility too, as it did for F5-TTS, which makes the hard-case set more valuable. That's a hypothesis from the architecture, not a measured result.

The same structure makes training cheap. With the LMs frozen, each patch's conditioning (`mu`, from the text-semantic and residual LMs) and its previous-patch condition are fixed functions of the sampled trajectory. The recipe caches them during the rollout, so the update re-runs only the 0.2B-param LocDiT on cached rows and never replays the 2B LM.

**For Qwen3-TTS, only the reward and data halves transfer.** All released checkpoints are 12 Hz codec LMs with a ConvNet decoder, so the RL problem is ordinary token-level policy optimization: GRPO/GSPO over the talker's codebook-0 tokens, plus the MTP head's residual codebooks. Qwen already ran GSPO with rule-based rewards in post-training, so gains on the base model will be smaller. The case where it would pay off is right after the [`qwen3-tts-transformers`](../../../examples/qwen3-tts-transformers) SFT recipe, to recover intelligibility on hard text that the single-speaker fine-tune lost. `rewards.py`, `hard_cases.py`, and `prepare_data.py` in `voxcpm2-lora/` don't depend on the model and can be reused there. This recipe doesn't implement the Qwen3-TTS policy side.

## How the VoxCPM2 job works

```
for each iteration, on every GPU:
  rollouts   prompts_per_gpu prompts × group_size samples
             VoxCPM2.generate(cfg=1.0), LocDiT forward swapped for SDERecorder:
               per patch: 10 Euler steps, 2 of them SDE steps (window start ∈ [1,3])
               cache (mu, cond, x_k, x_{k+1}, t_k, t_{k+1}) for the SDE steps
  rewards    Whisper-large-v3 → 1-WER   ECAPA → SIM vs prompt   DNSMOS P.835 OVRL
             redraw groups where no reward varies
             if WER > 0.5: SIM = MOS = 0      (gate; not in the paper)
             r = Σ λ_k · r_k / std_global(r_k);  A = group-normalize(r), clip ±5
  update     recompute old log-probs + LoRA-off reference means on the cached rows
             num_updates minibatch steps: clipped surrogate + β·KL, grads all-reduced
```

| File | Purpose |
| --- | --- |
| `flow_grpo.py` | SDE step and log-prob, `SDERecorder` (drop-in for `UnifiedCFM.forward`), cached-row re-scoring, GRPO loss |
| `rewards.py` | ASR (Whisper en / Paraformer zh), ECAPA and WavLM SIM, DNSMOS, std-normalized combination, group advantages |
| `hard_cases.py` | LWR / SMR / GSR text synthesis |
| `prepare_data.py` | LibriTTS-R → `train.jsonl` (with hard cases mixed in at `--hard_fraction`), `dev_easy.jsonl`, `dev_hard.jsonl` (held-out speakers) |
| `train.py` | The torchrun training loop, distributed eval, VoxCPM-format LoRA checkpoints |
| `test_flow_grpo.py` | CPU tests: the SDE keeps the right marginals, the recorder matches VoxCPM's Euler sampler, cached rows reproduce rollout log-probs, gradients reach the LoRA |

## Run it

```bash
cd training-jobs/recipes/rl/tts_flow_grpo/voxcpm2-lora
truss train push config.py
```

The default is one 8×H100 node, matching the paper's GPU count. Rollouts are the bottleneck because each GPU generates its own samples sequentially, so more GPUs means more samples per update rather than faster steps. For a cheap end-to-end check, set `GPU_COUNT = 1` in `config.py` and run `NUM_ITERS=2 NUM_TRAIN=200 MAX_TRAIN_CLIPS=1000 NUM_EVAL=8`. You can export these in `run.sh` or add them to `environment_variables`.

Add an `hf_access_token` [secret](https://app.baseten.co/settings/secrets) before pushing. To log to W&B, also add `wandb_api_key` and uncomment the two W&B lines in `config.py`.

Run the CPU tests locally (they need `torch` and `voxcpm`):

```bash
pip install -r requirements.txt && python -m pytest test_flow_grpo.py
```

## Hyperparameters

| Knob | Default | Source |
| --- | --- | --- |
| LoRA | r=32, α=64 on LocDiT `q,k,v,o,gate,up,down` (9.2M params) | Paper uses r=32, α=64, ~10M params on the flow model |
| `lr` | 1e-4, linear decay to 0 over 10k optimizer steps | Paper (CosyVoice 3) |
| `inference_timesteps` | 10 | VoxCPM2 default; paper uses 10 for CosyVoice 3 |
| SDE window | 2 steps, start ∈ [1, 3] | Paper (CosyVoice 3) |
| `noise_level` | 0.5 | Paper (0.1 oscillated) |
| Reward weights | ASR 1.0, SIM 1.0, DNSMOS 0.4, each ÷ global batch std | Paper |
| `prompts_per_gpu` × `group_size` | 4 × 8 (256 rollouts per iteration on 8 GPUs) | Paper: 512 rollouts per iteration, groups of 8 |
| `num_updates` | 8 minibatch steps per iteration | Paper |
| `clip_range` | 1e-3 | Not given in the paper; see note below |
| `kl_beta` | 0.01 (KL to the LoRA-off reference) | Not given in the paper |
| `adv_clip` | 5 | Flow-GRPO |
| `asr_gate` | 0.5: zero the SIM and DNSMOS rewards when WER > 0.5 | Addition; see "Differences from the paper" |
| Hard cases | 1/3 of train rows | Paper: 20k hard + 40k easy |
| `hard_replay_prob` | 0 (off) | Addition: re-samples prompts whose group-mean WER > 15% |

**Clip range.** Log-probs are averaged over the 64×4 latent patch, as in Flow-GRPO, so importance ratios stay close to 1, and the clip range has to be far tighter than an LLM's 0.2. Flow-GRPO's image default of 1e-4 is too tight here. In a CPU sweep on real VoxCPM2 rollouts (fp32, lr 1e-4, repeated updates on one batch), one Adam step moved the median |Δlog p| by about 5e-4:
- at `clip_range=1e-4`, 89% of rows were clipped after the first update and 99% by the fourth;
- at `1e-3`, 19% were clipped after the first update, 74% by the fourth, and 99% by the eighth.

In `train.py`, each of the `num_updates` minibatches holds different rollouts, but the policy keeps moving, so the late minibatches in an iteration contribute less. Watch `train/clip_frac`. If it sits near 1, widen `clip_range`, lower `lr`, or cut `num_updates`.

## What to watch

- `reward/asr`, `reward/sim`, `reward/mos`: training rewards, sampled without CFG and through the SDE, so they read lower than eval numbers.
- `eval_dev_easy/*` and `eval_dev_hard/*`: CFG 2.0, deterministic ODE, fixed seeds, held-out speakers. These are the numbers to compare checkpoints on. `sim_eval` comes from WavLM-base-plus-sv, which the policy never trains against. If `sim` (ECAPA, the reward) climbs while `sim_eval` stays flat, the policy is gaming the reward model.
- `eval_dev_hard/wer`: whether hard-case training is working. Listen to a few samples too, because Whisper can quietly drop repeated words.
- `train/logp_drift`: the gap between rollout-time and re-scored log-probs. It should be about 1e-5 (bf16 batching noise). A value near 1 means the cached rows don't match what was sampled.
- `time/rollout` vs `time/train`: rollouts should dominate. The update only touches the LocDiT.

## Use a checkpoint

Checkpoints land in `$BT_CHECKPOINT_DIR/step_NNNNNN/` as `lora_weights.safetensors` plus `lora_config.json`. voxcpm 2.0.3 doesn't read `lora_config.json` on its own and falls back to a rank-8 LM+DiT LoRA that doesn't match, so pass the config explicitly:

```python
import json
from voxcpm import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig

ckpt = "step_000600"
cfg = LoRAConfig(**json.load(open(f"{ckpt}/lora_config.json"))["lora_config"])
tts = VoxCPM.from_pretrained("openbmb/VoxCPM2", lora_config=cfg, lora_weights_path=ckpt)
wav = tts.generate(
    text="She said she said she would be here by noon.",
    prompt_wav_path="speaker.wav",
    prompt_text="Transcript of speaker.wav.",
)
```

## Differences from the paper

- **Speaker models.** The paper's reward uses ERes2Net and its eval uses a WavLM-large verifier. This recipe uses speechbrain ECAPA for the reward and WavLM-base-plus-sv for eval. The split between a reward model and an independent eval model is kept, but the absolute SIM numbers aren't comparable to the paper's SS1/SS2.
- **Data.** English only by default (LibriTTS-R `train.clean.360`, dev on `test.clean` speakers). The paper also trained on WenetSpeech4TTS (zh). Rows with `"lang": "zh"` work: ASR switches to Paraformer and hard cases split on characters.
- **Intelligibility gate.** In the CPU smoke run, a no-CFG rollout of "The cat sat sat sat on the mat." looped "set, set, set, …" for 8.6 s (WER 27.6, ASR reward 0). Because it had higher ECAPA SIM and DNSMOS than the correct-length sample, the paper's additive reward still gave it the **positive** advantage. `--asr_gate 0.5` zeroes SIM and MOS for any sample above 50% WER, so clean-sounding babble can't win. Set `--asr_gate 0` for the paper's exact reward. `reward/gated_frac` logs how often the gate fires.
- **Group refill.** The paper drops groups with zero reward std and refills the batch. This recipe redraws up to 3× per slot, then keeps the group (zero advantage) so every rank does the same number of updates.
- **Not reproduced yet.** The code passed CPU unit tests and a CPU smoke run on the real VoxCPM2 weights: rollouts through the recorder, reward scoring, re-scoring with zero log-prob drift, three LoRA updates, then save and reload through `VoxCPM`. It hasn't completed a GPU training run, so there are no VoxCPM2 before/after numbers here yet.
