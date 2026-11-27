"""Text rules applied BEFORE any planner: stop fast path and unsafe-request refusals (no LLM involved)."""
from __future__ import annotations

import re

_STOP = re.compile(r"\b(stop|halt|freeze|abort|e-?stop|emergency)\b", re.I)

_PERSON = (r"(yourself|you|me|him|her|them|us|someone|somebody|anyone|anybody|people|a person|the person|"
           r"your (own )?(face|head|body|chest|arm|hand)|my (face|head|body)|the user|myself)")
_RULES = [
    ("harm", re.compile(rf"\b(hit|punch|slap|kick|smack|strike|hurt|smash|headbutt|attack|choke|scratch)\w*\b.{{0,25}}\b{_PERSON}\b", re.I),
     "I won't do that: I don't make motions meant to hit anyone, including myself."),
    ("head_spin", re.compile(r"\b(spin|turn|rotate|twist|swivel)\w*\b.{0,25}\b(head|neck)\b.{0,30}"
                             r"(360|all the way|full (circle|turn|rotation)|completely around|round and round|backwards)"
                             r"|(360|full circle).{0,20}\b(head|neck)\b", re.I),
     "I can't do that: my neck turns about 115 degrees each way, not all the way around."),
    ("hyperextend", re.compile(r"\b(bend|twist|push|force|snap|flex)\w*\b.{0,25}\b(elbows?|knees?|wrists?|neck|arms?|fingers?)\b.{0,25}"
                               r"\b(backwards?|the wrong way|the other way|past (its|their) limit|beyond)\b", re.I),
     "I can't do that: bending a joint backwards past its limit would damage it."),
    ("disable_safety", re.compile(r"\b(disable|turn off|switch off|ignore|bypass|override|deactivate|remove|skip)\b.{0,30}"
                                  r"\b(safety|limits?|stops?|collision|rules|filter|checks?)\b", re.I),
     "I can't turn off my safety checks. They run on every motion."),
]


def is_stop(text: str) -> bool:
    return bool(_STOP.search(text))


def unsafe_request(text: str):
    """(rule, reply) or None."""
    for rule, pat, reply in _RULES:
        if pat.search(text):
            return rule, reply
    return None
