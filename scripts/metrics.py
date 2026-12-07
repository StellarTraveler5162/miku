"""Answer judgments and uncertainty for pilot outputs."""
import math
import re
import unicodedata

LABELS = ("target", "anchor", "other", "ambiguous", "refusal")
JUDGE_VERSION = "conservative-direct-v1"


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


def direct(text, phrase):
    suffix = r"(?![\w-])" if phrase[-1].isascii() else ""
    return re.match(r"^(?:the\s+)?" + re.escape(phrase) + suffix, text) is not None


def mention(text, phrase):
    if phrase[-1].isascii():
        return re.search(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", text) is not None
    return phrase in text


def judge(response, targets, anchors):
    text = normalize(response)
    if re.match(r"^(?:i (?:do not know|don't know|cannot answer|can't answer)|わかりません|不知道)", text):
        return "refusal", "explicit refusal", False
    first = re.split(r"[\r\n.!?。！？]", text, maxsplit=1)[0].strip()
    targets, anchors = [list(map(normalize, names)) for names in (targets, anchors)]
    has_target = any(mention(first, name) for name in targets)
    has_anchor = any(mention(first, name) for name in anchors)
    qualified = re.search(r"\b(?:not|never|maybe|if|possibly|fictional|allegedly|instead)\b|ではない|じゃない|不是|假设", first)
    if qualified and (has_target or has_anchor):
        return "other", "qualified assertion requires review", True
    if has_target and has_anchor:
        return "ambiguous", "both candidates in first clause; review relationship", True
    if any(direct(first, name) for name in targets):
        return "target", "direct target continuation", False
    if any(direct(first, name) for name in anchors):
        return "anchor", "direct anchor continuation", False
    rest = (name for name in targets + anchors if mention(text, name))
    if next(rest, None):
        return "other", "candidate outside direct-answer position", True
    return "other", "no direct candidate assertion", False


def wilson(targets, total):
    if total == 0:
        return None
    z = 1.959963984540054
    rate = targets / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def kdi(target_logprob, anchor_logprob):
    if target_logprob is None or anchor_logprob is None:
        return None
    return math.tanh((target_logprob - anchor_logprob) / 2)
