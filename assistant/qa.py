"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SECTION_HEADING = re.compile(r"^###\s+((?:\d+(?:\.\d+)?|[A-Z](?:\.\d+)?)\s+.+?)\s*$", re.MULTILINE)
_WORD = re.compile(r"[a-z]+\d+|\d+(?:\.\d+)?|[a-z]+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "do", "does", "for", "from",
    "get", "give", "has", "have", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "our", "please", "the", "their", "they", "to", "we", "what", "when",
    "where", "which", "who", "why", "with", "you", "your", "many", "company", "pay", "paid", "india",
    "cover", "covers", "this", "that", "these", "those", "will", "would", "should",
    "could", "must", "employee", "employees", "long", "end",
}
_SYNONYMS = {
    "accommodation": {"hotel"},
    "accommodations": {"hotel"},
    "allowance": {"allowance", "benefit"},
    "benefits": {"benefit", "allowance"},
    "combine": {"combining", "combined", "together"},
    "combining": {"combine", "combined", "together"},
    "combined": {"combine", "combining", "together"},
    "duration": {"period", "length"},
    "insurance": {"insured"},
    "lodging": {"hotel"},
    "maternity": {"pregnancy"},
    "memory": {"ram"},
    "parents": {"parent"},
    "ram": {"memory"},
    "remote": {"home"},
    "reimbursement": {"reimburse", "claim"},
    "reimbursements": {"reimburse", "claim"},
    "vacation": {"leave"},
    "vacations": {"leave"},
    "together": {"combine", "combining", "combined"},
    "wfh": {"home", "work"},
    "wifi": {"internet"},
}


def _normalise_word(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def _tokens(text: str) -> list[str]:
    words = []
    for raw_word in _WORD.findall(text.lower()):
        if raw_word in _STOP_WORDS:
            continue
        word = _normalise_word(raw_word)
        if word not in _STOP_WORDS:
            words.append(word)
    return words


def _section_chunks(text: str) -> list[dict[str, str]]:
    headings = list(_SECTION_HEADING.finditer(text))
    chunks = []
    for index, match in enumerate(headings):
        section_number, title = match.group(1).split(maxsplit=1)
        if section_number.startswith("A."):
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[match.end():end]
        next_chapter = re.search(r"^##\s+", body, re.MULTILINE)
        if next_chapter:
            body = body[:next_chapter.start()]
        lines = body.splitlines()
        table_headers: list[str] = []
        paragraph: list[str] = []

        def add_paragraph() -> None:
            if not paragraph:
                return
            content = " ".join(line.strip() for line in paragraph).strip()
            paragraph.clear()
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", content):
                sentence = re.sub(r"\s+", " ", sentence).strip()
                sentence = re.sub(r"[*_`]", "", sentence)
                if sentence:
                    chunks.append({"section": section_number, "title": title, "text": sentence})

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                add_paragraph()
                continue
            if stripped.startswith("|") and stripped.endswith("|"):
                add_paragraph()
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                if cells and all(set(cell) <= {"-", ":"} for cell in cells):
                    continue
                if not table_headers:
                    table_headers = cells
                    continue
                details = [
                    f"{table_headers[cell_index]}: {cell}"
                    for cell_index, cell in enumerate(cells)
                    if cell and cell_index < len(table_headers)
                ]
                if details:
                    chunks.append({
                        "section": section_number,
                        "title": title,
                        "text": "; ".join(details),
                    })
                continue
            if not stripped:
                add_paragraph()
                continue
            paragraph.append(re.sub(r"^\s*[-*]\s+", "", stripped))
        add_paragraph()
    return chunks


def _expanded_query(question: str) -> list[str]:
    terms = _tokens(question)
    expanded = list(terms)
    for term in terms:
        expanded.extend(_SYNONYMS.get(term, ()))
    return list(dict.fromkeys(expanded))


def _matched_query_concepts(question: str, matched: set[str]) -> set[str]:
    concepts = set()
    for term in _tokens(question):
        alternatives = {_normalise_word(term)}
        alternatives.update(_normalise_word(word) for word in _SYNONYMS.get(term, ()))
        if alternatives & matched:
            concepts.add(term)
    return concepts


def _rank_chunks(question: str, chunks: list[dict[str, str]]) -> list[tuple[float, dict[str, str], set[str]]]:
    query = _expanded_query(question)
    if not query or not chunks:
        return []

    documents = [
        _tokens(f"{chunk['title']} {chunk['text']}")
        for chunk in chunks
    ]
    document_frequencies: dict[str, int] = {}
    for document in documents:
        for term in set(document):
            document_frequencies[term] = document_frequencies.get(term, 0) + 1

    average_length = sum(map(len, documents)) / len(documents)
    ranked = []
    for chunk, document in zip(chunks, documents):
        frequencies: dict[str, int] = {}
        for term in document:
            frequencies[term] = frequencies.get(term, 0) + 1
        score = 0.0
        matched: set[str] = set()
        for term in query:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            matched.add(term)
            inverse_frequency = math.log(
                1 + (len(documents) - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            length_norm = frequency + 1.2 * (0.25 + 0.75 * len(document) / average_length)
            score += inverse_frequency * frequency * 2.2 / length_norm
        title_terms = set(_tokens(chunk["title"]))
        score += 6.0 * len(title_terms & set(query))
        if re.search(r"\b(how many|how much|how long|what (?:is|are)|limit|amount)\b", question.lower()):
            if re.search(r"\d", chunk["text"]):
                score += 3.0
        if re.search(r"\b(how much|amount|cost|bonus|budget)\b", question.lower()):
            if re.search(r"[₹$]\s*[\d,]+", chunk["text"]):
                score += 3.5
        grade = re.search(r"\b(g[1-4])\b", question.lower())
        if grade and chunk["text"].lower().startswith(f"grade: {grade.group(1)};"):
            score += 3.0
        if re.search(r"\b(balance|balances|entitlement|entitled|annual)\b", question.lower()):
            if re.search(r"\b(gets?|receive|entitled)\b", chunk["text"].lower()) and re.search(
                r"\b\d+\s+days?\b.*\bleave year\b", chunk["text"].lower()
            ):
                score += 4.5
        if re.search(r"\b(max(?:imum)?|how many|most)\b", question.lower()) and re.search(
            r"\bup to\s+\d+\s+days?\s+a week\b", chunk["text"].lower()
        ):
            score += 3.5
        if re.search(r"\b(wfh|work from home)\b", question.lower()) and re.search(
            r"\bweek(?:ly)?\b", question.lower()
        ) and re.search(r"\bup to\s+\d+\s+days?\s+a week\b", chunk["text"].lower()):
            score += 14.0
        if re.search(r"\b(wfh|work from home|remote)\b", question.lower()) and re.search(
            r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", question.lower()
        ) and "anchor day" in chunk["text"].lower():
            score += 14.0
        if chunk["text"].lower().startswith("example:") and "example" not in question.lower():
            score -= 7.0
        ranked.append((score, chunk, matched))
    ranked.sort(key=lambda result: result[0], reverse=True)
    return ranked


def _is_supported(
    question: str, ranked: list[tuple[float, dict[str, str], set[str]]]
) -> bool:
    if not ranked:
        return False
    score, chunk, matched = ranked[0]
    concepts = _matched_query_concepts(question, matched)
    if score < 0.75 or not concepts:
        return False
    if len(concepts) >= 2:
        return True

    term = next(iter(concepts))
    rank_terms = [
        candidate
        for candidate in ranked
        if term in _tokens(f"{candidate[1]['title']} {candidate[1]['text']}")
    ]
    sections = {candidate[1]["section"] for candidate in rank_terms}
    return len(sections) <= 5 and score >= 1.0 and term in _tokens(chunk["title"])


def _answer_text(question: str, ranked: list[tuple[float, dict[str, str], set[str]]]) -> tuple[str, str] | None:
    if not _is_supported(question, ranked):
        return None

    question_words = set(_tokens(question))
    hotel_mentioned = bool(
        question_words & {"hotel", "accommodation", "lodging"}
    )
    grade_mentioned = bool(re.search(r"\bg[1-4]\b", question.lower()))
    hotel_limit_question = bool(
        question_words & {"limit", "cap", "per", "night", "diem", "rate", "price"}
    )
    if hotel_mentioned and hotel_limit_question and not grade_mentioned:
        rows = [
            chunk[1]["text"]
            for chunk in ranked
            if chunk[1]["section"] == "6.2" and chunk[1]["text"].startswith("Grade: ")
        ]
        if rows:
            uplift = next(
                (
                    chunk[1]["text"]
                    for chunk in ranked
                    if chunk[1]["section"] == "6.2" and "hotel limits above" in chunk[1]["text"]
                ),
                "",
            )
            response = "Grade-based hotel limits per night: " + ". ".join(rows)
            if uplift:
                response += ". " + uplift
            return response[:800], "6.2"
    elif hotel_mentioned and hotel_limit_question and grade_mentioned:
        if any(chunk[1]["section"] == "6.2" and chunk[1]["text"].startswith("Grade: ") for chunk in ranked):
            ranked = [
                candidate
                for candidate in ranked
                if not (
                    candidate[1]["section"] == "6.2"
                    and candidate[1]["text"].lower().startswith("example:")
                )
            ]

    status_mentioned = bool(
        re.search(r"\b(probation|confirmed|manager|g[1-4])\b", question.lower())
    )
    if "notice" in question_words and "period" in question_words and not status_mentioned:
        rows = [
            chunk[1]["text"]
            for chunk in ranked
            if chunk[1]["section"] == "8.1" and chunk[1]["text"].startswith("Status: ")
        ]
        if rows:
            return "Notice period depends on status: " + ". ".join(rows), "8.1"

    selected = [ranked[0]]
    covered = set(ranked[0][2])
    target_section = ranked[0][1]["section"]
    for candidate in ranked[1:]:
        if len(selected) == 3:
            break
        score, chunk, matched = candidate
        if score < max(0.65, ranked[0][0] * 0.4) or not (matched - covered):
            continue
        concepts = _matched_query_concepts(question, matched)
        new_concepts = concepts - _matched_query_concepts(question, covered)
        if not new_concepts:
            continue
        if chunk["section"] != target_section:
            if len(concepts) < 2:
                continue
            title_concepts = _matched_query_concepts(question, set(_tokens(chunk["title"])))
            if not new_concepts & title_concepts:
                continue
        selected.append(candidate)
        covered.update(matched)

    sentences = []
    for _, chunk, _ in selected:
        if chunk["text"] not in sentences:
            sentences.append(chunk["text"])
    response = " ".join(sentences)
    response = re.sub(r"\s+", " ", response).strip()
    if len(response) > 800:
        response = response[:797].rsplit(" ", 1)[0] + "..."
    return response, target_section


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    if not isinstance(question, str) or not question.strip():
        return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
    if re.search(r"\b(old|previous|superseded|outdated|2020|2021|2022|2023|2024)\b", question.lower()):
        return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
    personal_balance = re.search(r"\b(my|i have|i've)\b", question.lower()) and re.search(
        r"\bbalances?\b", question.lower()
    )
    personal_leave_count = re.search(
        r"\bhow many\b.*\bleaves?\b.*\bdo i have\b", question.lower()
    )
    if personal_balance or personal_leave_count:
        return {"answer": "The handbook does not give your personal balance. Please ask HR.", "section": None}

    question_words = set(_tokens(question))
    leave_categories = {
        "casual", "earned", "sick", "maternity", "paternity", "bereavement", "marriage",
        "floating", "lwp", "cl", "el", "sl",
    }
    if question_words & {"leave", "vacation"} and re.search(r"\bhow many\b", question.lower()):
        if not question_words & leave_categories:
            return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}

    insurance_terms = {"insurance", "insured", "coverage", "cover"}
    insurance_types = {"health", "medical", "parent", "life", "term", "accident", "family", "group"}
    if question_words & insurance_terms and not question_words & insurance_types:
        return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}

    chunks = _section_chunks(load_handbook())
    ranked = _rank_chunks(question, chunks)
    result = _answer_text(question, ranked)
    if result is None:
        return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}

    answer_text, section_number = result
    section = next(
        (chunk["title"] for chunk in chunks if chunk["section"] == section_number),
        section_number,
    )
    return {"answer": answer_text, "section": f"{section_number} {section}"}
