"""The agent: one LangGraph graph whose steps can be switched on and off.

    followup? -> (rework the previous answer) | route? -> retrieve -> grade? -> (rewrite -> retrieve)? -> generate -> critique? -> answer
                              \\-> web search -> generate from web results (labelled) -> answer

The three strategies from the papers are just different switch settings of this one graph, so
they can be compared fairly on the same questions (see STRATEGIES below):
- corrective (Corrective RAG, Yan et al. 2024): GRADE the retrieved passages; if none are relevant,
  rewrite the query and retry once, then fall back to a WEB search.
- self_rag (Self-RAG style, Asai et al. 2023): after answering, CRITIQUE whether every claim is
  supported by the passages; regenerate once if not, refuse if it still is not.
- adaptive (Adaptive-RAG, Jeong et al. 2024): ROUTE the question first. Small talk skips retrieval,
  easy questions use the small model, hard ones the large model (this is also the model router).
- full: all of the above together.

Why a graph and not a loop of if-statements: each step is a small named function, the allowed
transitions are explicit, and `trace` records what happened, which makes the behaviour easy to test
and to explain.
"""
import json
import operator
import re
from dataclasses import dataclass, replace
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent import prompts
from app.agent.guardrails import filter_injected, looks_like_injection
from app.agent.websearch import WebSearchError
from app.memory.client import MemoryUnavailable
from app.memory.extract import SELF_REFERENCE
from app.rag.answer import (NOT_FOUND, SYSTEM_PROMPT, Answer, build_context, extract_citations,
                            normalize_brackets, source_tag)


@dataclass(frozen=True)
class AgentConfig:
    route: bool = False      # Adaptive-RAG: classify the question first and pick the model size
    grade: bool = False      # Corrective RAG: judge passages, rewrite the query if all are weak
    critique: bool = False   # Self-RAG style: check the answer is supported, regenerate once
    web: bool = False        # fall back to web search when the documents do not cover it
    memory: bool = False     # recall long-term facts about the user (needs deps.memory)
    history: bool = False    # use recent chat turns to turn a follow-up into a standalone question
    followup: bool = False   # answer "visualize that" / "explain simpler" from the previous answer, no search
    answer_size: str = "large"  # which model writes the answer when route is off
    top_k: int = 5
    max_rewrites: int = 1


STRATEGIES = {
    "basic": AgentConfig(),
    "corrective": AgentConfig(grade=True, web=True),
    "self_rag": AgentConfig(critique=True),
    "adaptive": AgentConfig(route=True),
    "full": AgentConfig(route=True, grade=True, critique=True, web=True),
}


@dataclass
class AgentDeps:
    retriever: object
    llms: dict            # {"small": llm, "large": llm}; each has complete(system, user) -> str
    web: object | None = None
    memory: object | None = None  # memory client: list(user_id), search(user_id, query, limit)


class State(TypedDict, total=False):
    question: str
    followup: bool  # set by check_followup: the message only asks to rework the previous answer
    asked: str   # the message exactly as the user typed it (question may be rewritten by contextualize)
    query: str
    user_id: str
    workspace: str
    route: str
    size: str
    history: list
    memories: list
    docs: list
    relevant: list
    used: list
    web_hits: list
    web_tried: bool
    rewrites: int
    regens: int
    verdict: str
    issues: str
    answer: str
    found: bool
    source: str
    citations: list
    trace: Annotated[list, operator.add]


def _json(text: str) -> dict | None:
    """Models sometimes wrap JSON in prose; pull out the first {...} and parse it."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


MAX_MEMORIES = 8  # a personal profile is small: with this few facts we show all of them


def _last_answer(history: list | None) -> str:
    """The most recent real answer in the chat (refusals do not count), or "" if there is none."""
    for turn in reversed(history or []):
        if turn["role"] == "assistant" and not turn["content"].startswith("I couldn't find this"):
            return turn["content"][:4000]
    return ""


def _refusal(why: str) -> dict:
    return {"answer": NOT_FOUND, "found": False, "source": "none", "citations": [],
            "trace": [f"refuse: {why}"]}


def build_agent(cfg: AgentConfig, deps: AgentDeps):
    small = deps.llms["small"]
    can_web = cfg.web and deps.web is not None

    def llm_for(s: State):
        return deps.llms[s.get("size") or cfg.answer_size]

    def recall(s: State) -> dict:
        """Load what we know about this user. user_id comes from the app, never from the model."""
        try:
            facts = deps.memory.list(s["user_id"])
            if len(facts) > MAX_MEMORIES:  # a big profile: keep the facts closest to this question
                facts = deps.memory.search(s["user_id"], s["question"], MAX_MEMORIES)
        except MemoryUnavailable as e:
            return {"memories": [], "trace": [f"memory: unavailable ({e})"]}
        texts = [f["text"] for f in facts if not looks_like_injection(f["text"])]
        return {"memories": texts, "trace": [f"memory: recalled {len(texts)} fact(s) about the user"]}

    def contextualize(s: State) -> dict:
        history = s.get("history") or []
        if not history:
            return {}
        chat = "\n".join(f"{t['role'].capitalize()}: {t['content'][:300]}" for t in history[-6:])
        q = small.complete(prompts.CONDENSE, f"Chat so far:\n{chat}\n\nLatest message: {s['question']}")
        q = q.strip().strip("\"'")
        if not q or len(q) > 400:
            return {"trace": ["history: kept the question as asked"]}
        changed = q != s["question"]
        return {"question": q, "query": q,
                "trace": [f"history: rewrote the follow-up as {q!r}" if changed else "history: question already standalone"]}

    def route(s: State) -> dict:
        out = _json(small.complete(prompts.ROUTE, s["question"])) or {}
        r = out.get("route")
        if r not in ("chitchat", "simple", "complex", "web"):
            r = "complex"  # unclear: take the most careful path
        size = "small" if r in ("chitchat", "simple") else "large"
        return {"route": r, "size": size, "trace": [f"route: {r} -> {size} model"]}

    def chitchat(s: State) -> dict:
        reply = small.complete(prompts.CHITCHAT, s["question"]).strip()
        return {"answer": reply, "found": True, "source": "none", "citations": [], "used": [],
                "trace": ["chitchat: answered without searching"]}

    def check_followup(s: State) -> dict:
        """Is this message only asking to rework the previous answer? Skipped (no model call) when the
        chat has no previous answer, so a first question costs nothing extra."""
        previous = _last_answer(s.get("history"))
        if not previous:
            return {"followup": False}
        # Show the model the plain text of the answer: the "From a web search" label and [citations] only distract it.
        plain = re.sub(r"\[[^\]]{1,80}\]", "", previous.removeprefix(prompts.WEB_LABEL))
        shown = f"Previous answer (start): {plain[:400]}\n\nLatest message: {s.get('asked') or s['question']}"
        out = _json(small.complete(prompts.FOLLOWUP, shown)) or {}
        yes = out.get("followup") is True
        return {"followup": yes, "trace": [f"followup: {'rework the previous answer' if yes else 'a new question'}"]}

    def rework(s: State) -> dict:
        """Follow-ups like "visualize that" work on the previous answer: searching again would find
        generic pages that do not match what the user just read."""
        previous = _last_answer(s.get("history"))
        text = normalize_brackets(llm_for(s).complete(
            prompts.REWORK,
            f"Previous answer:\n{previous}\n\nUser request: {s.get('asked') or s['question']}").strip())
        if text.startswith("I couldn't find this"):
            return {"found": False, "trace": ["rework: needs new facts, falling back to search"]}
        return {"answer": text, "found": True, "source": "chat", "citations": [], "used": [],
                "trace": ["rework: answered from the previous answer, no search"]}

    def retrieve(s: State) -> dict:
        hits = deps.retriever.search(user_id=s["user_id"], workspace=s["workspace"],
                                     query=s["query"], top_k=cfg.top_k)
        safe, dropped = filter_injected(hits)
        trace = [f"retrieve: {len(hits)} passages for {s['query']!r}"]
        if dropped:
            trace.append(f"guardrail: dropped {len(dropped)} passage(s) that look like injected instructions")
        return {"docs": safe, "trace": trace}

    def grade(s: State) -> dict:
        docs = s["docs"]
        if not docs:
            return {"relevant": [], "trace": ["grade: nothing retrieved"]}
        listing = "\n\n".join(f"Passage {i}:\n{d['text'][:600]}" for i, d in enumerate(docs, 1))
        out = _json(small.complete(prompts.GRADE, f"Question: {s['question']}\n\n{listing}"))
        nums = out.get("relevant") if out else None
        if not isinstance(nums, list):
            return {"relevant": docs, "trace": ["grade: grader failed, keeping all passages"]}
        keep = [docs[i - 1] for i in nums if isinstance(i, int) and 1 <= i <= len(docs)]
        return {"relevant": keep, "trace": [f"grade: {len(keep)} of {len(docs)} passages relevant"]}

    def rewrite(s: State) -> dict:
        q = small.complete(prompts.REWRITE, s["question"]).strip().strip("\"'")[:200] or s["question"]
        return {"query": q, "rewrites": s.get("rewrites", 0) + 1, "trace": [f"rewrite: {q!r}"]}

    def _write_answer(s: State, feedback: str = "") -> dict:
        hits = s["relevant"] if cfg.grade else s["docs"]
        memories = s.get("memories") or []
        if not hits and not memories:
            return {**_refusal("no passages to answer from"), "used": []}
        facts = ("Known facts about the user:\n" + "\n".join(f"- {m}" for m in memories) + "\n\n") if memories else ""
        user = f"{facts}Passages:\n{build_context(hits) if hits else '(none)'}\n\nQuestion: {s['question']}"
        if feedback:
            user += "\n\n" + feedback
        system = SYSTEM_PROMPT + (prompts.MEMORY_NOTE if memories else "")
        text = normalize_brackets(llm_for(s).complete(system, user).strip())
        if text.startswith("I couldn't find this"):
            return {"answer": NOT_FOUND, "found": False, "source": "none", "citations": [],
                    "used": hits, "trace": ["generate: model says the passages do not contain the answer"]}
        source = "documents" if hits else "memory"
        return {"answer": text, "found": True, "source": source, "used": hits,
                "citations": extract_citations(text, hits),
                "trace": [f"generate: answered from {len(hits)} passages" if hits
                          else "generate: answered from what is known about the user"]}

    def generate(s: State) -> dict:
        return _write_answer(s)

    def regenerate(s: State) -> dict:
        out = _write_answer(s, prompts.REGENERATE_NOTE.format(issues=s.get("issues") or "unsupported claims"))
        out["regens"] = s.get("regens", 0) + 1
        out["trace"] = ["regenerate: rewriting the answer with only supported claims"] + out["trace"]
        return out

    def critique(s: State) -> dict:
        out = _json(small.complete(
            prompts.CRITIQUE, f"Passages:\n{build_context(s['used'])}\n\nAnswer:\n{s['answer']}")) or {}
        verdict = out.get("verdict")
        if verdict not in ("supported", "partly", "unsupported"):
            verdict = "supported"  # a broken critic must not block a good answer
        return {"verdict": verdict, "issues": str(out.get("unsupported_claims") or ""),
                "trace": [f"critique: {verdict}"]}

    def refuse(s: State) -> dict:
        return _refusal("no reliable evidence")

    def web_search(s: State) -> dict:
        try:
            hits = deps.web.search(s["question"])
        except WebSearchError as e:
            return {"web_hits": [], "web_tried": True, "trace": [f"web: {e}"]}
        safe, dropped = filter_injected(hits)
        trace = [f"web: {len(hits)} results"]
        if dropped:
            trace.append(f"guardrail: dropped {len(dropped)} web result(s) that look like injected instructions")
        return {"web_hits": safe, "web_tried": True, "trace": trace}

    def generate_web(s: State) -> dict:
        hits = s["web_hits"]
        listing = "\n\n".join(f"Result {i} [{source_tag(h)}]:\n{h['text']}" for i, h in enumerate(hits, 1))
        text = normalize_brackets(llm_for(s).complete(
            prompts.WEB_SYSTEM, f"Results:\n{listing}\n\nQuestion: {s['question']}").strip())
        if text.startswith("I couldn't find this"):
            return {**_refusal("web results do not contain the answer"), "used": hits}
        return {"answer": prompts.WEB_LABEL + text, "found": True, "source": "web", "used": hits,
                "citations": extract_citations(text, hits), "trace": ["generate: answered from web results (labelled)"]}

    # ---- transitions -------------------------------------------------------------------
    def route_next(s: State) -> str:
        if s["route"] == "chitchat":
            return "chitchat"
        return "web_search" if s["route"] == "web" and can_web else "retrieve"

    def followup_next(s: State) -> str:
        return "rework" if s.get("followup") else "next"

    def rework_next(s: State) -> str:
        return "end" if s["found"] else "next"  # needs new facts: carry on with the normal search path

    def grade_next(s: State) -> str:
        if s["relevant"]:
            return "generate"
        if s.get("memories") and SELF_REFERENCE.search(s["question"]):
            return "generate"  # probably a question about the user: memory may answer it, so skip rewrite/web
        if s.get("rewrites", 0) < cfg.max_rewrites:
            return "rewrite"
        return "web_search" if can_web else "refuse"

    def generate_next(s: State) -> str:
        if not s["found"]:
            return "web_search" if can_web and not s.get("web_tried") else "end"
        return "critique" if cfg.critique else "end"

    def critique_next(s: State) -> str:
        if s["verdict"] == "supported":
            return "end"
        if s.get("regens", 0) < 1:
            return "regenerate"
        return "refuse" if s["verdict"] == "unsupported" else "end"

    def regenerate_next(s: State) -> str:
        return "critique" if s["found"] else "end"  # a refusal needs no checking

    def web_next(s: State) -> str:
        return "generate_web" if s.get("web_hits") else "refuse"

    # ---- wiring (only the nodes this configuration can reach) -----------------------------
    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    # Optional first steps, in order: recall memories about the user, rewrite a follow-up question.
    first = "route" if cfg.route else "retrieve"
    chain = [name for name, on in (("recall", cfg.memory and deps.memory is not None),
                                   ("contextualize", cfg.history), ("check_followup", cfg.followup)) if on]
    for name in chain:
        g.add_node(name, {"recall": recall, "contextualize": contextualize, "check_followup": check_followup}[name])
    steps = ["START"] + chain + [first]
    for a, b in zip(steps, steps[1:]):
        if a == "check_followup":
            continue  # wired below: it either reworks the previous answer or carries on to `first`
        g.add_edge(START if a == "START" else a, b)
    if cfg.followup:
        g.add_node("rework", rework)
        g.add_conditional_edges("check_followup", followup_next, {"rework": "rework", "next": first})
        g.add_conditional_edges("rework", rework_next, {"end": END, "next": first})
    if cfg.route:
        g.add_node("route", route)
        g.add_node("chitchat", chitchat)
        route_targets = {"chitchat": "chitchat", "retrieve": "retrieve"}
        if can_web:
            route_targets["web_search"] = "web_search"
        g.add_conditional_edges("route", route_next, route_targets)
        g.add_edge("chitchat", END)
    if cfg.grade:
        g.add_node("grade", grade)
        g.add_node("rewrite", rewrite)
        g.add_edge("retrieve", "grade")
        grade_targets = {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"}
        if can_web:
            grade_targets["web_search"] = "web_search"
        g.add_conditional_edges("grade", grade_next, grade_targets)
        g.add_edge("rewrite", "retrieve")
    else:
        g.add_edge("retrieve", "generate")
    gen_targets = {"end": END}
    if can_web:
        gen_targets["web_search"] = "web_search"
    if cfg.critique:
        gen_targets["critique"] = "critique"
        g.add_node("critique", critique)
        g.add_node("regenerate", regenerate)
        g.add_conditional_edges("critique", critique_next,
                                {"end": END, "regenerate": "regenerate", "refuse": "refuse"})
        g.add_conditional_edges("regenerate", regenerate_next, {"critique": "critique", "end": END})
    g.add_conditional_edges("generate", generate_next, gen_targets)
    if can_web:
        g.add_node("web_search", web_search)
        g.add_node("generate_web", generate_web)
        g.add_conditional_edges("web_search", web_next, {"generate_web": "generate_web", "refuse": "refuse"})
        g.add_edge("generate_web", END)
    if cfg.grade or can_web or cfg.critique:
        g.add_node("refuse", refuse)
        g.add_edge("refuse", END)
    return g.compile()


def run_agent(question: str, *, user_id: str, workspace: str, cfg: AgentConfig, deps: AgentDeps,
              answer_size: str | None = None, top_k: int | None = None,
              history: list | None = None) -> Answer:
    """`history` = recent chat turns [{"role", "content"}, ...], oldest first (only used if cfg.history)."""
    if answer_size or top_k:
        cfg = replace(cfg, answer_size=answer_size or cfg.answer_size, top_k=top_k or cfg.top_k)
    final = build_agent(cfg, deps).invoke({
        "question": question, "asked": question, "query": question, "user_id": user_id, "workspace": workspace,
        "size": cfg.answer_size, "rewrites": 0, "regens": 0, "trace": [],
        "history": history or [], "memories": []})
    return Answer(answer=final["answer"], found=final["found"], citations=final.get("citations", []),
                  retrieved=final.get("used") or final.get("docs") or [],
                  source=final.get("source", "none"), trace=final["trace"],
                  memories_used=final.get("memories") or [])
