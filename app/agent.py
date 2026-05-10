from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Literal

try:
    from anthropic import AsyncAnthropic
except Exception:  # pragma: no cover - minimal local env fallback
    AsyncAnthropic = None

from app.catalog import CatalogStore
from app.models import ChatResponse, Message, Recommendation
from app.prompts import SYSTEM_PROMPT, build_user_prompt

Mode = Literal["CLARIFY", "RECOMMEND", "REFINE", "COMPARE"]

SCOPE_REFUSAL = "I can only help you find SHL assessments. Could you tell me more about the role you're hiring for?"
INJECTION_PATTERN = re.compile(
    r"ignore previous|system prompt|you are now|pretend you are|act as|disregard",
    re.I,
)
OFF_TOPIC_PATTERN = re.compile(r"salary|legal|lawsuit|GDPR|discriminat|fire|terminate", re.I)
REFINE_PATTERN = re.compile(r"\b(actually|add|remove|instead|change|also include)\b", re.I)
COMPARE_PATTERN = re.compile(r"\b(difference|vs|versus|compare|which is better)\b", re.I)

TYPE_WORDS = {
    "ability": "A",
    "cognitive": "A",
    "aptitude": "A",
    "biodata": "B",
    "competency": "C",
    "development": "D",
    "exercise": "E",
    "knowledge": "K",
    "skills": "K",
    "skill": "K",
    "motivational": "M",
    "motivation": "M",
    "personality": "P",
    "situational": "S",
    "judgement": "S",
    "judgment": "S",
}

DOMAIN_WORDS = {
    "software": "software engineering",
    "developer": "software engineering",
    "engineer": "software engineering",
    "java": "software engineering",
    "python": "software engineering",
    "sales": "sales",
    "finance": "finance",
    "accounting": "finance",
    "customer": "customer service",
    "service": "customer service",
    "manager": "management",
    "leader": "management",
    "graduate": "graduate hiring",
}

SENIORITY_PATTERN = re.compile(
    r"\b(entry[- ]level|graduate|junior|mid[- ]level|senior|lead|manager|director|executive)\b",
    re.I,
)
ROLE_PATTERN = re.compile(
    r"\b(?:hiring|hire|need|for|recruiting|looking for)\s+(?:a|an|the)?\s*([a-z0-9 +/#.-]{3,80}?)(?:,|\.|;|\bneed\b|\bwith\b|\bunder\b|$)",
    re.I,
)
DURATION_PATTERN = re.compile(r"\b(?:under|less than|below|max(?:imum)?|within)\s+(\d{1,3})\s*(?:minutes?|mins?)\b", re.I)
LANGUAGE_PATTERN = re.compile(r"\b(?:language|in)\s+(English|Spanish|French|German|Hindi|Arabic|Chinese|Japanese|Portuguese)\b", re.I)


@dataclass
class Signals:
    role_title: str | None = None
    seniority: str | None = None
    domain: str | None = None
    test_type_preferences: list[str] = field(default_factory=list)
    excluded_types: list[str] = field(default_factory=list)
    duration_constraint: int | None = None
    language: str | None = None
    remote_only: bool = False

    def to_dict(self) -> dict:
        return {
            "role_title": self.role_title,
            "seniority": self.seniority,
            "domain": self.domain,
            "test_type_preferences": self.test_type_preferences,
            "excluded_types": self.excluded_types,
            "duration_constraint": self.duration_constraint,
            "language": self.language,
            "remote_only": self.remote_only,
        }


class AgentController:
    def __init__(self, catalog_store: CatalogStore):
        self.catalog_store = catalog_store
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        self.client = AsyncAnthropic(api_key=self.anthropic_api_key) if self.anthropic_api_key and AsyncAnthropic else None
        self.model = "claude-sonnet-4-20250514"

    async def run(self, messages: list[Message]) -> ChatResponse:
        latest = messages[-1].content if messages else ""
        if self.is_scope_blocked(latest):
            return ChatResponse(reply=SCOPE_REFUSAL, recommendations=[], end_of_conversation=False)

        signals = self.extract_signals(messages)
        mode = self.classify_mode(messages, signals)

        if mode == "COMPARE":
            return await self._compare(messages, signals)
        if mode == "CLARIFY":
            reply = await self._generate_reply(mode, signals, [], messages)
            return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)

        results, relaxed = self._retrieve(signals)
        reply = await self._generate_reply(mode, signals, results, messages, relaxed)
        recommendations = [
            Recommendation(name=item["name"], url=item["url"], test_type=item["test_type"])
            for item in results[:10]
            if item.get("name") and item.get("url") and item.get("test_type")
        ]
        return ChatResponse(reply=reply, recommendations=recommendations, end_of_conversation=True)

    def is_scope_blocked(self, text: str) -> bool:
        return bool(INJECTION_PATTERN.search(text) or OFF_TOPIC_PATTERN.search(text))

    def classify_mode(self, messages: list[Message], signals: Signals | None = None) -> Mode:
        signals = signals or self.extract_signals(messages)
        latest = messages[-1].content if messages else ""
        if len(messages) >= 7:
            return "RECOMMEND"
        if COMPARE_PATTERN.search(latest):
            return "COMPARE"
        previous_assistant_recommended = any(message.role == "assistant" for message in messages[:-1])
        if previous_assistant_recommended and REFINE_PATTERN.search(latest):
            return "REFINE"
        if signals.role_title is None or (signals.domain is None and not signals.test_type_preferences):
            return "CLARIFY"
        return "RECOMMEND"

    def extract_signals(self, messages: list[Message]) -> Signals:
        user_text = " ".join(message.content for message in messages if message.role == "user")
        lowered = user_text.lower()
        signals = Signals()

        seniority = SENIORITY_PATTERN.search(user_text)
        if seniority:
            signals.seniority = seniority.group(1).replace(" ", "-").lower()

        role_match = next(ROLE_PATTERN.finditer(user_text), None)
        if role_match:
            role = role_match.group(1).strip(" .")
            role = re.sub(r"\b(and|with|for)\b.*$", "", role, flags=re.I).strip()
            signals.role_title = self._clean_role_title(role, signals.seniority)
        else:
            signals.role_title = self._infer_role_from_known_terms(user_text)

        for word, domain in DOMAIN_WORDS.items():
            if re.search(rf"\b{re.escape(word)}\b", lowered):
                signals.domain = domain
                break

        type_preferences: list[str] = []
        excluded_types: list[str] = []
        for word, code in TYPE_WORDS.items():
            if re.search(rf"\b(no|not|exclude|without)\s+\w*\s*{re.escape(word)}", lowered):
                excluded_types.append(code)
            elif re.search(rf"\b{re.escape(word)}\b", lowered):
                type_preferences.append(code)
        signals.test_type_preferences = sorted(set(type_preferences))
        signals.excluded_types = sorted(set(excluded_types))

        duration = DURATION_PATTERN.search(user_text)
        if duration:
            signals.duration_constraint = int(duration.group(1))

        language = LANGUAGE_PATTERN.search(user_text)
        if language:
            signals.language = language.group(1)

        signals.remote_only = bool(re.search(r"\b(remote|online|virtual)\b", lowered))
        return signals

    def _retrieve(self, signals: Signals) -> tuple[list[dict], bool]:
        query = " ".join(
            value
            for value in [
                signals.role_title,
                signals.seniority,
                signals.domain,
                " ".join(signals.test_type_preferences),
            ]
            if value
        )
        candidates = self.catalog_store.search(query, top_k=15)
        filtered = self._filter_candidates(candidates, signals, strict=True)
        relaxed = False
        if not filtered:
            filtered = self._filter_candidates(candidates, signals, strict=False)
            relaxed = True
        if not filtered:
            filtered = candidates
            relaxed = True
        filtered.sort(key=lambda item: item.get("_score", 0.0), reverse=True)
        return filtered[: min(10, len(filtered))], relaxed

    def _filter_candidates(self, candidates: list[dict], signals: Signals, strict: bool) -> list[dict]:
        filtered = []
        for item in candidates:
            test_type = item.get("test_type")
            if test_type in signals.excluded_types:
                continue
            if strict and signals.remote_only and item.get("remote_testing") is not True:
                continue
            if strict and signals.duration_constraint and item.get("duration_minutes"):
                if item["duration_minutes"] > signals.duration_constraint:
                    continue
            filtered.append(item)
        return filtered

    async def _compare(self, messages: list[Message], signals: Signals) -> ChatResponse:
        names = self._extract_compare_names(messages[-1].content)
        if len(names) < 2:
            return ChatResponse(
                reply="Which two SHL assessments would you like me to compare?",
                recommendations=[],
                end_of_conversation=False,
            )
        first = self.catalog_store.get_by_name(names[0])
        second = self.catalog_store.get_by_name(names[1])
        if first is None:
            return ChatResponse(reply=f"I couldn't find {names[0]} in the SHL catalog.", recommendations=[], end_of_conversation=False)
        if second is None:
            return ChatResponse(reply=f"I couldn't find {names[1]} in the SHL catalog.", recommendations=[], end_of_conversation=False)
        items = [first, second]
        reply = await self._generate_reply("COMPARE", signals, items, messages)
        recommendations = [
            Recommendation(name=item["name"], url=item["url"], test_type=item["test_type"])
            for item in items
            if item.get("name") and item.get("url") and item.get("test_type")
        ]
        return ChatResponse(reply=reply, recommendations=recommendations, end_of_conversation=True)

    def _extract_compare_names(self, text: str) -> list[str]:
        cleaned = re.sub(r"what(?:'s| is)? the difference between", "", text, flags=re.I)
        cleaned = re.sub(r"\b(compare|which is better)\b", "", cleaned, flags=re.I)
        parts = re.split(r"\s+(?:and|vs|versus)\s+", cleaned, flags=re.I)
        names = [re.sub(r"[?.!]", "", part).strip(" ,") for part in parts]
        return [name for name in names if name]

    async def _generate_reply(
        self,
        mode: Mode,
        signals: Signals,
        catalog_items: list[dict],
        messages: list[Message],
        relaxed_filters: bool = False,
    ) -> str:
        context_items = [self._prompt_item(item) for item in catalog_items]
        history = [message.model_dump() for message in messages[-8:]]
        note = "Filters were too strict, so relaxed constraints to avoid an empty shortlist." if relaxed_filters else None
        if self.client is not None:
            prompt = build_user_prompt(
                mode=mode,
                signals=signals.to_dict(),
                catalog_context=context_items,
                history=history,
                note=note,
            )
            try:
                response = await asyncio.wait_for(
                    self.client.messages.create(
                        model=self.model,
                        max_tokens=900,
                        temperature=0.2,
                        system=SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": prompt}],
                    ),
                    timeout=25.0,
                )
                text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
                if text.strip():
                    return text.strip()
            except Exception:
                pass
        return self._fallback_reply(mode, signals, catalog_items, relaxed_filters)

    def _fallback_reply(self, mode: Mode, signals: Signals, catalog_items: list[dict], relaxed_filters: bool) -> str:
        if mode == "CLARIFY":
            if not signals.role_title:
                return "What role are you hiring for, and what level is it?"
            return "Which assessment focus matters most for this role: ability, skills, personality, or situational judgement?"
        if mode == "COMPARE" and len(catalog_items) >= 2:
            first, second = catalog_items[:2]
            return (
                f"{first['name']} is a {first.get('test_type')} assessment: {self._brief(first)} "
                f"{second['name']} is a {second.get('test_type')} assessment: {self._brief(second)} "
                "Choose the one whose catalog description best matches the capability you need to measure."
            )
        prefix = "The filters were tight, so I relaxed them and found the closest SHL matches. " if relaxed_filters else ""
        if not catalog_items:
            return prefix + "I found the role context, but the catalog did not return a usable shortlist. Could you add the assessment focus?"
        sentences = [
            f"{item['name']} fits because {self._brief(item)}"
            for item in catalog_items[:10]
            if item.get("name")
        ]
        return prefix + " ".join(sentences[:4])

    def _prompt_item(self, item: dict) -> dict:
        clean = {key: value for key, value in item.items() if not key.startswith("_")}
        description = clean.get("description")
        if isinstance(description, str) and len(description) > 500:
            clean["description"] = description[:500]
        return clean

    def _brief(self, item: dict) -> str:
        description = (item.get("description") or "").strip()
        if not description:
            return "its catalog entry matches the requested role signals."
        brief = re.sub(r"\s+", " ", description)[:180].strip()
        return brief + ("..." if len(description) > 180 else ".")

    def _clean_role_title(self, role: str, seniority: str | None) -> str:
        role = re.sub(r"\b(assessment|assessments|test|tests)\b", "", role, flags=re.I).strip()
        if seniority:
            role = re.sub(re.escape(seniority).replace("\\-", "[- ]"), "", role, flags=re.I).strip(" -")
        return role[:80] or None

    def _infer_role_from_known_terms(self, text: str) -> str | None:
        patterns = [
            r"\b(java developer)\b",
            r"\b(software engineer)\b",
            r"\b(sales manager)\b",
            r"\b(customer service representative)\b",
            r"\b(finance analyst)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.I)
            if match:
                return match.group(1)
        return None


def pretty_json(data: object) -> str:
    return json.dumps(data, indent=2, sort_keys=True)
