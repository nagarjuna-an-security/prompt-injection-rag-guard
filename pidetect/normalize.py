"""Text normalization applied before detection (defends against simple obfuscation)."""
import base64, re, unicodedata

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")


def _decode_b64_chunks(text: str) -> str:
    extra = []
    for m in _B64.findall(text):
        try:
            dec = base64.b64decode(m + "=" * (-len(m) % 4), validate=False).decode("utf-8")
            if dec.isprintable() and sum(c.isalpha() or c.isspace() for c in dec) / max(len(dec), 1) > 0.8:
                extra.append(dec)
        except Exception:
            pass
    return " ".join(extra)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    t = t + " " + _decode_b64_chunks(text).lower()          # append decoded payloads
    t = re.sub(r"(?<=\b\w)[\s\.\-_]+(?=\w\b)", "", t)         # i g n o r e -> ignore
    leet = t.translate(_LEET)
    t = t + " " + leet if leet != t else t                    # keep both forms
    return re.sub(r"\s+", " ", t).strip()
