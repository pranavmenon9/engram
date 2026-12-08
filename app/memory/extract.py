"""Rules for what is worth remembering. Saving every message would fill the memory with noise
and cost an LLM call per message, so a fact must pass four gates before it is stored:

1. Cheap gate: only messages where the user talks about themselves ("I", "my", "we", "prefer"...)
   are even looked at. Most document questions never reach the LLM.
2. LLM extraction: the model lists DURABLE facts about the user (role, goals, projects, preferences
   about how answers should look) and ignores questions about the documents, one-off tasks,
   temporary states and anything the assistant said.
3. Safety filters: sensitive data (passwords, keys, card or ID numbers) and anything that looks like
   an instruction to an AI is dropped, so memory cannot be used to smuggle in a prompt injection.
4. Size: at most 3 facts per message, each one short sentence.
"""
import json
import re

from app.agent.guardrails import looks_like_injection

SELF_REFERENCE = re.compile(
    r"\b(i|i'm|i’m|i've|i’ve|i'd|i'll|me|my|mine|myself|we|we're|our|ours|prefer|always|never|remember)\b",
    re.IGNORECASE)
SENSITIVE = re.compile(
    r"(password|passcode|\bpin\b|api[ _-]?key|secret|token|credit card|card number|cvv|\bssn\b|aadhaar|"
    r"passport|bank account|account number|\b\d{12,19}\b)", re.IGNORECASE)

MAX_FACTS_PER_MESSAGE = 3
MAX_FACT_CHARS = 200

EXTRACT = """You decide what a personal assistant should remember about its user for FUTURE conversations.
From the user's message, list durable facts about the USER: their role or background, goals, ongoing projects,
tools they use, and preferences about how answers should be written (length, format, language).
Do NOT list: questions about document content, one-off tasks, temporary states, opinions about a topic,
anything the assistant said, or sensitive data (passwords, keys, card or ID numbers, health, exact address).
Write each fact as one short standalone sentence starting with "User". If nothing is worth remembering,
return an empty list. Reply with JSON only: {"facts": ["User ...", ...]}"""


def worth_checking(message: str) -> bool:
    return len(message.strip()) >= 12 and bool(SELF_REFERENCE.search(message))


def clean_facts(facts) -> list[str]:
    """Keep only well-formed, safe, short facts (see gate 3 and 4 above)."""
    out: list[str] = []
    for f in facts if isinstance(facts, list) else []:
        if not isinstance(f, str):
            continue
        f = " ".join(f.split())
        if not f.lower().startswith("user") or len(f) > MAX_FACT_CHARS or len(f) < 8:
            continue
        if SENSITIVE.search(f) or looks_like_injection(f):
            continue
        out.append(f)
    return out[:MAX_FACTS_PER_MESSAGE]


def extract_facts(llm, message: str) -> list[str]:
    text = llm.complete(EXTRACT, message[:1500])
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return clean_facts(data.get("facts") if isinstance(data, dict) else None)


def remember_turn(memory, llm, user_id: str, message: str) -> list[dict]:
    """Run the gates and store what survives. Returns what the memory server reported."""
    if SENSITIVE.search(message) or not worth_checking(message):
        return []
    return [memory.add(user_id, fact) for fact in extract_facts(llm, message)]
