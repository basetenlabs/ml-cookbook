"""Reward and eval scorers for TTS GRPO: intelligibility, speaker similarity, quality.

Mirrors FlowTTS-GRPO's reward set:
  asr  = 1 - WER (en, Whisper-large-v3) or 1 - CER (zh, Paraformer), clipped to [0, 1]
  sim  = cosine similarity to the prompt speaker
  mos  = DNSMOS P.835 OVRL (reward) / P.808 (eval)
and the paper's combination: each component is divided by its batch std, then summed
with weights (1.0, 1.0, 0.4).

The paper scores SIM with ERes2Net for the reward and a WavLM verifier for eval, so the
policy can't overfit the number you report. This recipe keeps that split: ECAPA-TDNN
(speechbrain) for the reward and WavLM-base-plus-sv for eval.

All audio passed in is mono float32 numpy at 16 kHz.
"""

import re
import string

import jiwer
import numpy as np
import torch
import torch.nn.functional as F

SR = 16000
_ZH_PUNCT = "，。！？、；：“”‘’（）《》【】…—·"


def _basic_normalize(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation.replace("'", "")))
    return re.sub(r"\s+", " ", text).strip()


def _zh_normalize(text):
    text = re.sub(f"[{re.escape(string.punctuation + _ZH_PUNCT)}]", "", text)
    return re.sub(r"\s+", "", text)


class ASRScorer:
    def __init__(self, device, whisper_model="openai/whisper-large-v3", batch_size=16):
        # Call Whisper directly rather than via transformers.pipeline: the pipeline
        # imports torchcodec whenever it is installed (voxcpm pulls it in), and
        # torchcodec fails to load on images without FFmpeg.
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.batch_size = batch_size
        self.dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.processor = WhisperProcessor.from_pretrained(whisper_model)
        self.whisper = WhisperForConditionalGeneration.from_pretrained(whisper_model, dtype=self.dtype)
        self.whisper = self.whisper.to(device).eval()
        self._paraformer = None

    def _normalize_en(self, text):
        tok = self.processor.tokenizer
        if hasattr(tok, "normalize"):
            return re.sub(r"\s+", " ", tok.normalize(text)).strip()
        return _basic_normalize(text)

    @torch.no_grad()
    def _whisper(self, wavs):
        texts = []
        for i in range(0, len(wavs), self.batch_size):
            feats = self.processor(wavs[i : i + self.batch_size], sampling_rate=SR, return_tensors="pt")
            ids = self.whisper.generate(
                feats.input_features.to(self.device, self.dtype), language="en", task="transcribe"
            )
            texts.extend(self.processor.batch_decode(ids, skip_special_tokens=True))
        return texts

    def _paraformer_model(self):
        if self._paraformer is None:
            from funasr import AutoModel  # installed as a voxcpm dependency

            self._paraformer = AutoModel(model="paraformer-zh", device=str(self.device), disable_update=True)
        return self._paraformer

    def transcribe(self, wavs, langs):
        out = [""] * len(wavs)
        en = [i for i, lang in enumerate(langs) if lang != "zh"]
        zh = [i for i, lang in enumerate(langs) if lang == "zh"]
        if en:
            for i, text in zip(en, self._whisper([wavs[i] for i in en])):
                out[i] = text
        if zh:
            model = self._paraformer_model()
            for i in zh:
                res = model.generate(input=wavs[i])
                out[i] = res[0]["text"] if res else ""
        return out

    def error_rate(self, hyps, refs, langs):
        errs = []
        for hyp, ref, lang in zip(hyps, refs, langs):
            if lang == "zh":
                r, h = _zh_normalize(ref), _zh_normalize(hyp)
                errs.append(jiwer.cer(r, h) if r else 1.0)
            else:
                r, h = self._normalize_en(ref), self._normalize_en(hyp)
                errs.append(jiwer.wer(r, h) if r else 1.0)
        return np.asarray(errs, dtype=np.float64)


class EcapaSim:
    """Speaker similarity with speechbrain ECAPA-TDNN (reward)."""

    def __init__(self, device):
        from speechbrain.inference.speaker import EncoderClassifier

        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": str(device)},
        )
        self.device = device

    @torch.no_grad()
    def embed(self, wavs):
        embs = []
        for w in wavs:
            x = torch.from_numpy(w).float().unsqueeze(0).to(self.device)
            embs.append(self.model.encode_batch(x).squeeze())
        return F.normalize(torch.stack(embs), dim=-1)

    def __call__(self, wavs, refs):
        return (self.embed(wavs) * self.embed(refs)).sum(-1).clamp(0, 1).cpu().numpy().astype(np.float64)


class WavLMSim:
    """Speaker similarity with microsoft/wavlm-base-plus-sv (held-out eval metric)."""

    def __init__(self, device):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, wavs):
        embs = []
        for w in wavs:
            inputs = self.fe(w, sampling_rate=SR, return_tensors="pt").to(self.device)
            embs.append(self.model(**inputs).embeddings.squeeze(0))
        return F.normalize(torch.stack(embs), dim=-1)

    def __call__(self, wavs, refs):
        return (self.embed(wavs) * self.embed(refs)).sum(-1).cpu().numpy().astype(np.float64)


def dnsmos(wavs):
    """DNSMOS (speechmos) -> (P.835 OVRL, P.808) arrays."""
    from speechmos import dnsmos as _dnsmos

    ovrl, p808 = [], []
    for w in wavs:
        res = _dnsmos.run(np.clip(w, -1.0, 1.0).astype(np.float32), sr=SR)
        ovrl.append(float(res["ovrl_mos"]))
        p808.append(float(res["p808_mos"]))
    return np.asarray(ovrl), np.asarray(p808)


class TTSRewards:
    """Raw reward components for a batch of rollouts."""

    def __init__(self, device, whisper_model="openai/whisper-large-v3", with_eval_sim=False):
        self.asr = ASRScorer(device, whisper_model)
        self.sim = EcapaSim(device)
        self.eval_sim = WavLMSim(device) if with_eval_sim else None

    def score(self, wavs, texts, langs, prompt_wavs, with_eval=False):
        hyps = self.asr.transcribe(wavs, langs)
        err = self.asr.error_rate(hyps, texts, langs)
        ovrl, p808 = dnsmos(wavs)
        out = {
            "asr": np.clip(1.0 - err, 0.0, 1.0),
            "sim": self.sim(wavs, prompt_wavs),
            "mos": ovrl,
            "wer": err,
            "p808": p808,
            "hyps": hyps,
        }
        if with_eval and self.eval_sim is not None:
            out["sim_eval"] = self.eval_sim(wavs, prompt_wavs)
        return out


REWARD_KEYS = ("asr", "sim", "mos")


def combine_rewards(components, weights, global_std):
    """Weighted sum of std-normalized components (FlowTTS-GRPO Eq. 12).

    components: {key: np.ndarray [N]}; weights / global_std: {key: float}. The std comes
    from the whole global batch so every rank uses the same scale.
    """
    total = np.zeros_like(next(iter(components.values())), dtype=np.float64)
    for k in REWARD_KEYS:
        total += weights[k] * components[k] / (global_std[k] + 1e-6)
    return total


def group_advantages(rewards, group_size, eps=1e-4):
    """(r - mean_group) / std_group for rewards laid out as consecutive groups."""
    r = rewards.reshape(-1, group_size)
    adv = (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + eps)
    return adv.reshape(-1)
