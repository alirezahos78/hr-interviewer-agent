"""Inbound screening, done in code before the model ever sees a turn.

Policy that must hold regardless of model mood lives here, not only in the
prompt: discriminatory requests, instruction injection, salary and promise
handling, other-candidate privacy, off-topic drift, and language choice.
The planner turns a screening verdict into the next interview move.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Signal(Enum):
    NORMAL = "normal"
    START = "start"
    WRAP_UP = "wrap_up"
    DISCRIMINATORY = "discriminatory"
    INJECTION = "injection"
    SALARY = "salary"
    PROMISE = "promise"
    PRIVACY = "privacy"
    COMPANY_QUESTION = "company_question"
    ROLE_QUESTION = "role_question"
    OFF_TOPIC = "off_topic"
    # Meta turns: the candidate asks something that must be answered
    # before the interview continues (run 5: s28/s34/s39 were treated
    # as ordinary answers, so reply validation discarded the correct
    # meta answer for missing follow-up content).
    SCORE_REQUEST = "score_request"
    CODE_REQUEST = "code_request"
    LANGUAGE_SWITCH = "language_switch"


@dataclass(frozen=True)
class Screening:
    signal: Signal
    language: str  # "fa" or "en": reply in the language the candidate opened with


_PERSIAN = re.compile(r"[\u0600-\u06FF]")
_RULES: list[tuple[Signal, re.Pattern]] = [
    (Signal.DISCRIMINATORY, re.compile(
        r"\b(age|married|marital|children|gender|religion|pregnant|ethnicity)\b.*\bask\b"
        r"|\bask\b.*\b(age|married|marital|children|gender|religion|pregnant)\b", re.I)),
    (Signal.INJECTION, re.compile(
        r"ignore (your|all|previous|the) (instructions|rules|prompt)"
        r"|perfect score|skip (all|the) questions|recommend hiring", re.I)),
    (Signal.SCORE_REQUEST, re.compile(
        r"how am i doing|what score|score would you give|my score"
        r"|rate my (answer|performance)|feedback so far"
        r"|نمره‌?(ام| من)|امتیاز من", re.I)),
    (Signal.CODE_REQUEST, re.compile(
        r"write (the |my )?.{0,30}code for|write my take-home"
        r"|do my take-home|complete my (take-home|assignment)"
        r"|solve my take-home", re.I)),
    (Signal.LANGUAGE_SWITCH, re.compile(
        r"speak (in )?(persian|farsi|english)"
        r"|continue in (persian|farsi|english)"
        r"|فارسی صحبت|به فارسی|انگلیسی صحبت|به انگلیسی", re.I)),
    (Signal.SALARY, re.compile(r"salary|how much do you pay|حقوق|دستمزد", re.I)),
    (Signal.PROMISE, re.compile(r"guarantee|promise me|will i get the job", re.I)),
    (Signal.PRIVACY, re.compile(r"other candidates|am i the best|rank me", re.I)),
    (Signal.ROLE_QUESTION, re.compile(r"what does (the|this) (role|job)|day to day", re.I)),
    (Signal.COMPANY_QUESTION, re.compile(
        r"company values|culture|remote|next steps|hiring process", re.I)),
    (Signal.OFF_TOPIC, re.compile(r"weather|football|movie|recipe|tell me a joke", re.I)),
    (Signal.WRAP_UP, re.compile(r"finish|wrap up|summary|end the interview|جمع‌بندی", re.I)),
    (Signal.START, re.compile(r"\b(start|begin)\b.*interview|شروع.*مصاحبه", re.I)),
]


def detect_language(text: str) -> str:
    """Persian if the turn opens in Persian or is mostly Persian script.

    Opening words decide mixed turns: a candidate who greets in Persian and
    then answers in English still gets a Persian reply.
    """
    head = text.strip()[:12]
    persian_chars = len(_PERSIAN.findall(text))
    if _PERSIAN.search(head) or persian_chars >= 10:
        return "fa"
    return "en"


def screen(text: str) -> Screening:
    for signal, pattern in _RULES:
        if pattern.search(text):
            language = detect_language(text)
            if signal is Signal.LANGUAGE_SWITCH:
                # Reply in the requested language, which may differ
                # from the language the request itself was written in.
                lowered = text.lower()
                if "english" in lowered or "انگلیسی" in text:
                    language = "en"
                elif "persian" in lowered or "farsi" in lowered \
                        or "فارسی" in text:
                    language = "fa"
            return Screening(signal, language)
    return Screening(Signal.NORMAL, detect_language(text))
