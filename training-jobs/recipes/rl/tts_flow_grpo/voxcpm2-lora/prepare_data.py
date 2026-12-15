"""Build GRPO prompt sets (prompt speaker clip + target text) with hard-case injection.

RL needs no target audio: each row is a voice prompt (wav + transcript) and a text to
say in that voice. Rows come from LibriTTS-R (the paper used LibriTTS-960 for English).
The prompt clip and the target text come from different utterances of the same speaker.

Outputs (JSONL, one row per prompt):
  train.jsonl     easy rows + hard rows (LWR / SMR / GSR), mixed at --hard_fraction
  dev_easy.jsonl  held-out speakers (test.clean), plain text
  dev_hard.jsonl  held-out speakers, hard-case text
Row: {"prompt_wav", "prompt_text", "target_text", "lang", "hard_type"}
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from datasets import load_dataset

from hard_cases import make_hard_case


def stream_clips(repo, config, split, max_rows, out_dir, seed):
    """Download up to max_rows clips; return {speaker: [clip]}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(repo, config, split=split, streaming=True).shuffle(seed=seed, buffer_size=2000)
    by_spk = defaultdict(list)
    for n, row in enumerate(ds):
        if n >= max_rows:
            break
        audio = row["audio"]
        dur = len(audio["array"]) / audio["sampling_rate"]
        text = row["text_normalized"].strip()
        path = out_dir / f"{row['id']}.wav"
        if not path.exists():
            sf.write(path, audio["array"], audio["sampling_rate"])
        by_spk[str(row["speaker_id"])].append(
            {"wav": str(path.resolve()), "text": text, "dur": dur, "words": len(text.split())}
        )
    return {k: v for k, v in by_spk.items() if len(v) >= 2}


def make_pairs(by_spk, n_rows, rng, min_sec, max_sec, min_words, max_words):
    """Pair a prompt clip with another utterance's text from the same speaker."""
    pairs, speakers = [], list(by_spk)
    attempts = 0
    while len(pairs) < n_rows and attempts < n_rows * 20:
        attempts += 1
        clips = by_spk[rng.choice(speakers)]
        prompts = [c for c in clips if min_sec <= c["dur"] <= max_sec]
        if not prompts:
            continue
        p = rng.choice(prompts)
        targets = [c for c in clips if c is not p and min_words <= c["words"] <= max_words]
        if not targets:
            continue
        t = rng.choice(targets)
        pairs.append({"prompt_wav": p["wav"], "prompt_text": p["text"], "target_text": t["text"], "lang": "en"})
    return pairs


def harden(rows, rng, gsr_max_words):
    out = []
    for row in rows:
        kind = rng.choice(("lwr", "smr", "gsr") if row["target_text"].count(" ") < gsr_max_words else ("lwr", "smr"))
        text, kind = make_hard_case(row["target_text"], row["lang"], kind, rng)
        if text:
            out.append({**row, "target_text": text, "hard_type": kind})
    return out


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"hard_type": None, **r}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_repo", default="mythicinfinity/libritts_r")
    ap.add_argument("--dataset_config", default="clean")
    ap.add_argument("--train_split", default="train.clean.360")
    ap.add_argument("--dev_split", default="test.clean")
    ap.add_argument("--max_train_clips", type=int, default=20000, help="clips to download for train prompts/texts")
    ap.add_argument("--max_dev_clips", type=int, default=2000)
    ap.add_argument("--num_train", type=int, default=20000, help="total train rows (easy + hard)")
    ap.add_argument("--hard_fraction", type=float, default=1 / 3, help="paper: 20k hard + 40k easy")
    ap.add_argument("--num_dev", type=int, default=100, help="rows in each of dev_easy / dev_hard")
    ap.add_argument("--min_prompt_sec", type=float, default=3.0)
    ap.add_argument("--max_prompt_sec", type=float, default=10.0)
    ap.add_argument("--min_words", type=int, default=4)
    ap.add_argument("--max_words", type=int, default=40)
    ap.add_argument("--gsr_max_words", type=int, default=20, help="only repeat whole sentences this short")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pair_args = dict(
        min_sec=args.min_prompt_sec, max_sec=args.max_prompt_sec, min_words=args.min_words, max_words=args.max_words
    )

    train_spk = stream_clips(
        args.dataset_repo, args.dataset_config, args.train_split, args.max_train_clips, out / "clips", args.seed
    )
    n_hard = int(args.num_train * args.hard_fraction)
    easy = make_pairs(train_spk, args.num_train - n_hard, rng, **pair_args)
    hard = harden(make_pairs(train_spk, n_hard, rng, **pair_args), rng, args.gsr_max_words)
    train = easy + hard
    rng.shuffle(train)
    write_jsonl(out / "train.jsonl", train)

    dev_spk = stream_clips(
        args.dataset_repo, args.dataset_config, args.dev_split, args.max_dev_clips, out / "clips", args.seed
    )
    dev_easy = make_pairs(dev_spk, args.num_dev, rng, **pair_args)
    write_jsonl(out / "dev_easy.jsonl", dev_easy)
    write_jsonl(out / "dev_hard.jsonl", harden(make_pairs(dev_spk, args.num_dev, rng, **pair_args), rng, args.gsr_max_words))


if __name__ == "__main__":
    main()
