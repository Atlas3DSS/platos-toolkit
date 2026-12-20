#!/usr/bin/env python3
"""Enforce lossless input and align lyric syllables in layer 4.

Use PCM WAV or FLAC before acoustic analysis or projection. The path
guard checks suffixes only. It cannot detect transcoding or verify
sample rates.
"""

from __future__ import annotations

import pathlib
import re
import sys
import unicodedata
from typing import Any, Dict, List, Sequence

LOSSLESS_EXTENSIONS = frozenset({".wav", ".flac", ".aiff", ".aif", ".pcm"})
FORBIDDEN_LOSSY_EXTENSIONS = frozenset(
    {".mp3", ".aac", ".opus", ".ogg", ".m4a", ".wma", ".webm"}
)

# IPA vowel nuclei regex (covers standard IPA + nasalized + long + archaic
# vowels)
IPA_VOWEL_CHARS = set("aeiouyɑɒæɐəɚɛɜɝɪɨɵøœɔʊʌʉɯɤ")
ORTHO_VOWEL_RE = re.compile(r"[aeiouyáéíóúàèìòùâêîôûäëïöüāēīōūæœøå]+", re.I)


def assert_lossless_audio_path(path: str | pathlib.Path) -> pathlib.Path:
    """Require an audio path with a supported lossless extension.

    Raises ValueError on any lossy or unknown compressed audio extension.
    """
    p = pathlib.Path(path)
    ext = p.suffix.lower()
    if ext in FORBIDDEN_LOSSY_EXTENSIONS:
        raise ValueError(
            f"LOSSLESS_BEFORE_PROJECTION_VIOLATION: lossy format '{ext}' "
            f"forbidden prior to projection ({p.name}); "
            "provide lossless 48kHz PCM .wav or .flac master."
        )
    if ext not in LOSSLESS_EXTENSIONS:
        raise ValueError(
            "LOSSLESS_BEFORE_PROJECTION_VIOLATION: unsupported/unverified "
            f"audio format '{ext}' ({p.name}); "
            f"allowed lossless extensions: {sorted(LOSSLESS_EXTENSIONS)}."
        )
    return p


def _count_ipa_syllables(segments: Sequence[str]) -> int:
    """Count syllable nuclei from canonical IPA segment list."""
    nuclei = 0
    in_vowel = False
    for seg in segments:
        base = unicodedata.normalize("NFD", seg)
        is_v = any(ch in IPA_VOWEL_CHARS for ch in base)
        if is_v and not in_vowel:
            nuclei += 1
            in_vowel = True
        elif not is_v:
            in_vowel = False
    return max(nuclei, 1 if segments else 0)


LANG_ALIASES: Dict[str, str] = {
    "en": "eng",
    "en_us": "eng",
    "en-us": "eng",
    "fr": "fra",
    "fr_fr": "fra",
    "la": "lat",
    "el": "ell",
    "grc": "grc",
    "de": "deu",
    "nl": "nld",
    "es": "spa",
    "it": "ita",
    "sa": "san",
}


def align_lyrics_to_meter(
    text: str,
    lang: str,
    bar_durations: Sequence[int],
    lexicon: Any | None = None,
) -> Dict[str, Any]:
    """Align words to meter pulses using the optional IPA lexicon.

    Use IPA syllable nuclei for matched words and spelling-based
    estimates for the remaining words.
    """
    canon_lang = LANG_ALIASES.get(lang.lower(), lang.lower())
    words = [
        w
        for w in re.findall(
            r"[^\W\d_']+(?:'[^\W\d_']+)?", text, flags=re.UNICODE
        )
        if w
    ]
    aligned_tokens: List[Dict[str, Any]] = []
    lex_hits = 0
    total_syllables = 0

    if lexicon is not None:
        lookups = lexicon.text_to_ipa(text, canon_lang)
        for lk in lookups:
            if lk.ipa and lk.source != "OOV_FAIL_CLOSED":
                lex_hits += 1
                syls = _count_ipa_syllables(lk.ipa)
                ipa_out = list(lk.ipa)
                src = lk.source
            else:
                syls = max(1, len(ORTHO_VOWEL_RE.findall(lk.word)))
                ipa_out = []
                src = "orthographic_nucleus_fallback"
            total_syllables += syls
            aligned_tokens.append(
                {
                    "word": lk.word,
                    "ipa": ipa_out,
                    "syllables": syls,
                    "authority": src,
                }
            )
    else:
        for w in words:
            syls = max(1, len(ORTHO_VOWEL_RE.findall(w)))
            total_syllables += syls
            aligned_tokens.append(
                {
                    "word": w,
                    "ipa": [],
                    "syllables": syls,
                    "authority": "orthographic_nucleus_fallback",
                }
            )

    # Distribute syllable nuclei deterministically onto additive bar durations
    n_slots = max(1, len(bar_durations))
    schedule = []
    slot_idx = 0
    for tok in aligned_tokens:
        for s_i in range(tok["syllables"]):
            schedule.append(
                {
                    "word": tok["word"],
                    "syllable_idx": s_i,
                    "is_word_initial": (s_i == 0),
                    "bar_slot": slot_idx % n_slots,
                    "dur_units": int(bar_durations[slot_idx % n_slots]),
                }
            )
            slot_idx += 1

    return {
        "lang": lang,
        "n_words": len(aligned_tokens),
        "lexicon_hits": lex_hits,
        "lexicon_hit_rate": round(lex_hits / max(len(aligned_tokens), 1), 4),
        "total_syllables": total_syllables,
        "syllables_aligned": len(schedule),
        "alignment_coverage": round(
            len(schedule) / max(total_syllables, 1), 4
        ),
        "tokens": aligned_tokens,
        "schedule": schedule,
    }


def load_verified_ipa_lexicon_if_present():
    """Load the verified IPA lexicon if its data directory exists."""
    scripts_dir = (
        pathlib.Path(__file__).resolve().parents[1] / "ancient_voice_log"
    )
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import verified_ipa_lexicon_and_gate as vipa

    if vipa.DEFAULT_LEXICON_DIR.exists():
        return vipa.VerifiedIpaLexicon(vipa.DEFAULT_LEXICON_DIR)
    return None
