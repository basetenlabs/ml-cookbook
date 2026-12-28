#!/bin/bash
set -eux

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -r requirements.txt

# ===================== Configuration =====================
# On Baseten, config.py mounts the weights and sets INIT_MODEL_PATH; locally this
# falls back to the HF repo id and downloads it.
INIT_MODEL_PATH="${INIT_MODEL_PATH:-openbmb/VoxCPM2}"
# Only $BT_CHECKPOINT_DIR survives the job; fall back to ./output locally.
OUTPUT_DIR="${BT_CHECKPOINT_DIR:-output}"
NUM_GPUS="${NUM_GPUS:-1}"
DATA_DIR="${DATA_DIR:-data}"

# Data: prompt speaker clips + target texts from LibriTTS-R, 1/3 of rows rewritten
# as hard cases (local/sparse word repetition, whole-sentence repetition).
NUM_TRAIN="${NUM_TRAIN:-20000}"
HARD_FRACTION="${HARD_FRACTION:-0.333}"
MAX_TRAIN_CLIPS="${MAX_TRAIN_CLIPS:-20000}"

# GRPO. Defaults follow FlowTTS-GRPO's CosyVoice3 setting where it states one.
NUM_ITERS="${NUM_ITERS:-600}"
PROMPTS_PER_GPU="${PROMPTS_PER_GPU:-4}"
GROUP_SIZE="${GROUP_SIZE:-8}"
NUM_UPDATES="${NUM_UPDATES:-8}"
LR="${LR:-1e-4}"
CLIP_RANGE="${CLIP_RANGE:-1e-3}"
KL_BETA="${KL_BETA:-0.01}"
W_ASR="${W_ASR:-1.0}"
W_SIM="${W_SIM:-1.0}"
W_MOS="${W_MOS:-0.4}"
ASR_GATE="${ASR_GATE:-0.5}"
HARD_REPLAY_PROB="${HARD_REPLAY_PROB:-0.0}"
EVAL_EVERY="${EVAL_EVERY:-50}"
SAVE_EVERY="${SAVE_EVERY:-50}"
NUM_EVAL="${NUM_EVAL:-100}"

export HF_HUB_ENABLE_HF_TRANSFER=1

if [ ! -f "${DATA_DIR}/train.jsonl" ]; then
    python prepare_data.py \
      --out_dir "${DATA_DIR}" \
      --num_train "${NUM_TRAIN}" \
      --hard_fraction "${HARD_FRACTION}" \
      --max_train_clips "${MAX_TRAIN_CLIPS}"
fi

torchrun --standalone --nproc_per_node "${NUM_GPUS}" train.py \
  --model_path "${INIT_MODEL_PATH}" \
  --train_jsonl "${DATA_DIR}/train.jsonl" \
  --dev_jsonls "${DATA_DIR}/dev_easy.jsonl" "${DATA_DIR}/dev_hard.jsonl" \
  --output_dir "${OUTPUT_DIR}" \
  --num_iters "${NUM_ITERS}" \
  --prompts_per_gpu "${PROMPTS_PER_GPU}" \
  --group_size "${GROUP_SIZE}" \
  --num_updates "${NUM_UPDATES}" \
  --lr "${LR}" \
  --clip_range "${CLIP_RANGE}" \
  --kl_beta "${KL_BETA}" \
  --w_asr "${W_ASR}" --w_sim "${W_SIM}" --w_mos "${W_MOS}" --asr_gate "${ASR_GATE}" \
  --hard_replay_prob "${HARD_REPLAY_PROB}" \
  --eval_every "${EVAL_EVERY}" \
  --save_every "${SAVE_EVERY}" \
  --num_eval "${NUM_EVAL}"
