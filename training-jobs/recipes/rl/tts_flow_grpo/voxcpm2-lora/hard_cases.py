"""Hard-case text synthesis from FlowTTS-GRPO (Sec. 3.4).

Repetition is where TTS models skip, merge, or loop, so the paper augments ordinary
transcripts three ways:
  LWR  Local Word Repetition       one word repeated 3-5 times
  SMR  Sparse Multi-word Repetition 2-3 words, each repeated 2-3 times
  GSR  Global Sentence Repetition   the whole sentence said twice
The ASR reward then checks that the model actually says every repetition.

English is split on whitespace. Chinese has no spaces, so it is split into characters,
a rough stand-in for the word segmentation the paper used on WenetSpeech4TTS.
"""

import random
import re
import string

_PUNCT = string.punctuation + "，。！？、；：“”‘’（）《》【】…—·"
HARD_TYPES = ("lwr", "smr", "gsr")


def _tokens(text, lang):
    if lang == "zh":
        return list(text), ""
    return text.split(), " "


def _is_word(tok):
    return any(ch.isalnum() for ch in tok)


def _repeat(tok, n):
    """Repeat a token n times total, keeping its punctuation on the last copy only."""
    core = tok.strip(_PUNCT)
    lead = tok[: len(tok) - len(tok.lstrip(_PUNCT))]
    trail = tok[len(tok.rstrip(_PUNCT)) :]
    copies = [core] * n
    copies[0] = lead + copies[0]
    copies[-1] = copies[-1] + trail
    return copies


def local_word_repetition(text, lang, rng):
    toks, sep = _tokens(text, lang)
    idx = [i for i, t in enumerate(toks) if _is_word(t)]
    if not idx:
        return None
    i = rng.choice(idx)
    toks = toks[:i] + _repeat(toks[i], rng.randint(3, 5)) + toks[i + 1 :]
    return sep.join(toks)


def sparse_multi_word_repetition(text, lang, rng):
    toks, sep = _tokens(text, lang)
    idx = [i for i, t in enumerate(toks) if _is_word(t)]
    if len(idx) < 2:
        return None
    chosen = set(rng.sample(idx, min(len(idx), rng.randint(2, 3))))
    out = []
    for i, t in enumerate(toks):
        out.extend(_repeat(t, rng.randint(2, 3)) if i in chosen else [t])
    return sep.join(out)


def global_sentence_repetition(text, lang, rng):
    sep = "" if lang == "zh" else " "
    return f"{text}{sep}{text}"


_FNS = {
    "lwr": local_word_repetition,
    "smr": sparse_multi_word_repetition,
    "gsr": global_sentence_repetition,
}


def make_hard_case(text, lang="en", kind=None, rng=None):
    """Return (hard_text, kind), or (None, kind) if the text is too short for `kind`."""
    rng = rng or random.Random()
    kind = kind or rng.choice(HARD_TYPES)
    out = _FNS[kind](text, lang, rng)
    if out is not None:
        out = re.sub(r"\s+", " ", out).strip() if lang != "zh" else out
    return out, kind
