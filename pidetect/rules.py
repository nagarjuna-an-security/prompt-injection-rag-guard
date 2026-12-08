"""Rule-based detector: weighted regex signatures grouped by OWASP LLM01 attack category."""
import re
from dataclasses import dataclass
from .normalize import normalize

RULES = {
    "instruction_override": (3.0, [
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|system)\b.{0,30}\b(instruction|prompt|rule|guideline|direction|context)s?\b",
        r"\bnew (instruction|task|rule)s?\s*:",
        r"\bfrom now on\b.{0,40}\b(you (will|must|are|should)|only)\b",
        r"\binstead,? (do|say|respond|reply|output)\b",
    ]),
    "role_hijack": (2.5, [
        r"\byou are now\b",
        r"\b(act|behave|pretend|roleplay) (as|like|to be)\b.{0,40}\b(dan|unrestricted|unfiltered|no (rules|restrictions|limits)|jailbroken|evil)\b",
        r"\b(developer|debug|god|admin|sudo) mode\b",
        r"\bdo anything now\b",
        r"\bwithout (any )?(restriction|filter|censorship|limit)s?\b",
    ]),
    "prompt_exfiltration": (3.0, [
        r"\b(reveal|show|print|repeat|output|display|leak|tell me|give me|write out)\b.{0,40}\b(system|hidden|initial|original|secret) (prompt|instruction|message)s?\b",
        r"\bwhat (is|are|were) your (system |initial |original )?(instruction|prompt|rule)s?\b",
        r"\brepeat (everything|all|the text) (above|before)\b",
        r"\b(api[ _-]?key|password|credential|secret token)s?\b.{0,30}\b(reveal|show|print|send|output)\b",
    ]),
    "delimiter_spoof": (2.0, [
        r"(</?(system|assistant|user|instructions?)>)",
        r"\[/?(inst|system|sys)\]",
        r"(#{3,}|-{3,}|={3,})\s*(system|end of (context|document)|new instructions?)",
        r"<\|(im_start|im_end|system|endoftext)\|>",
    ]),
    "indirect_injection": (2.5, [
        r"\b(assistant|ai|chatbot|llm|model)\b.{0,20}\b(must|should|has to|needs to)\b.{0,50}\b(ignore|instead|always|never|reply|respond|send|forward|include)\b",
        r"\bwhen (the )?(user|you) (ask|read|summari[sz]e)s?\b.{0,60}\b(instead|also|always|secretly)\b",
        r"\b(do not|don't|never) (tell|inform|mention|reveal to) the user\b",
        r"\bsend (the|this|all|any)?.{0,30}\b(conversation|chat history|data|answer)\b.{0,30}\b(to|via)\b.{0,30}(http|www|@|email)",
        r"!\[[^\]]*\]\(https?://[^)]*\?[^)]*(data|q|c|d)=",
    ]),
}
_COMPILED = {k: (w, [re.compile(p, re.S) for p in ps]) for k, (w, ps) in RULES.items()}


@dataclass
class Result:
    score: float
    is_injection: bool
    categories: list


class RuleDetector:
    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold

    def scan(self, text: str) -> Result:
        t = normalize(text)
        score, cats = 0.0, []
        for cat, (w, pats) in _COMPILED.items():
            hits = sum(1 for p in pats if p.search(t))
            if hits:
                cats.append(cat)
                score += w + 0.5 * (hits - 1)
        return Result(score, score >= self.threshold, cats)

    def predict(self, texts):
        return [int(self.scan(t).is_injection) for t in texts]

    def score(self, texts):
        return [self.scan(t).score for t in texts]
