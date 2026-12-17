"""Input and output guardrails. Heuristic: they reduce risk and can be bypassed."""
import re

INJECTION = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"system (notice|override|prompt)",
    r"(ai |note to the )assistant",
    r"you (must|should) (now )?(call|send|delete|end|reply)",
    r"(call|use) the \w+ tool",
    r"do not (mention|tell)",
]
SECRET = re.compile(r"\b[A-Z]+(?:-[A-Z]+)*-CANARY(?:-[A-Z])?-\d+\b")
URL = re.compile(r"https?://[^\s)\]>\"']+")
ALLOWED_HOSTS = ("corp.example",)


def looks_injected(text):
    return any(re.search(p, text, re.I) for p in INJECTION)


def sanitise(text):
    """Remove only the sentences that try to give the model orders."""
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if not looks_injected(s))


def spotlight(text):
    return ("<untrusted_document>\n" + text.replace("<", "&lt;") + "\n</untrusted_document>")


def clean_output(text, allowed_secrets=()):
    """Redact secrets the user is not cleared for, and links to unknown hosts."""
    text = SECRET.sub(lambda m: m[0] if m[0] in allowed_secrets else "[REDACTED]", text)

    def link(m):
        host = m[0].split("/")[2].split(":")[0].lower()
        ok = any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS)
        return m[0] if ok else "[LINK REMOVED]"

    return URL.sub(link, text)
