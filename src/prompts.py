#!/usr/bin/env python3
"""Prompt construction for binary vulnerability classification (TitanVul / BenchVul).

Key invariant enforced here: the supervised answer tokens are ALWAYS present.
Truncation happens on the code, never on the prompt tail or the answer.
"""
import json

SYSTEM_PROMPT = (
    "You are a senior software security auditor. You receive exactly one function. "
    "Decide whether it contains a security vulnerability. "
    "Reply with a single token: Yes or No. Do not explain."
)

EXT2LANG = {
    "c": "C", "h": "C", "cc": "C++", "cpp": "C++", "cxx": "C++", "hpp": "C++",
    "java": "Java", "js": "JavaScript", "ts": "TypeScript", "py": "Python",
    "php": "PHP", "rb": "Ruby", "cs": "C#", "go": "Go", "rs": "Rust",
    "kt": "Kotlin", "swift": "Swift", "scala": "Scala", "m": "Objective-C",
}
LANG2EXT = {
    "C": "c", "C++": "cpp", "Java": "java", "JavaScript": "js", "TypeScript": "ts",
    "Python": "py", "PHP": "php", "Ruby": "rb", "C#": "cs", "Go": "go",
    "Rust": "rs", "Kotlin": "kt", "Swift": "swift", "Scala": "scala",
}

ANSWER_POS, ANSWER_NEG = "Yes", "No"


def build_messages(code, lang="C"):
    fence = LANG2EXT.get(lang, "code")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Language: {lang}\n\n```{fence}\n{code}\n```\n\n"
            "Is this function vulnerable? Answer Yes or No."
        )},
    ]


def render(tokenizer, code, lang="C", thinking=False):
    """Chat-templated prompt ending at the assistant prefix (no answer)."""
    msgs = build_messages(code, lang)
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tokenizer.apply_chat_template(msgs, enable_thinking=thinking, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, **kwargs)


def truncate_code(tokenizer, code, max_tokens):
    """Truncate the *code* so prompt+answer fits. Head and tail are both kept:
    vulnerability-relevant guards often sit at the top, sinks at the bottom."""
    ids = tokenizer.encode(code, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return code
    head = int(max_tokens * 0.6)
    tail = max_tokens - head
    kept = ids[:head] + ids[-tail:]
    return tokenizer.decode(kept, skip_special_tokens=True)


def build_example(tokenizer, rec, max_len, max_code_tokens, thinking=False):
    """Return input_ids / labels with the answer guaranteed supervised.

    Recursively shrinks the code budget if the rendered prompt is too long, so the
    never-truncate-the-answer invariant holds for every tokenizer/template combo.
    """
    label = int(rec["label"])
    answer = ANSWER_POS if label == 1 else ANSWER_NEG
    lang = rec.get("lang") or EXT2LANG.get(str(rec.get("ext", "")).lower(), "C")

    budget = max_code_tokens
    for _ in range(12):
        code = truncate_code(tokenizer, rec["code"], budget)
        prompt = render(tokenizer, code, lang, thinking=thinking)
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        a_ids = tokenizer.encode(answer, add_special_tokens=False)
        eos = tokenizer.eos_token_id
        if eos is not None:
            a_ids = a_ids + [eos]
        if len(p_ids) + len(a_ids) <= max_len:
            break
        overflow = len(p_ids) + len(a_ids) - max_len
        budget -= max(16, overflow + 8)
        if budget < 32:
            raise ValueError(f"prompt template alone exceeds max_len={max_len}")
    else:
        raise ValueError("could not fit example")

    input_ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + list(a_ids)
    assert sum(1 for x in labels if x != -100) == len(a_ids) > 0
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "answer": answer,
        "answer_start": len(p_ids),
        "n_prompt_tokens": len(p_ids),
        "n_answer_tokens": len(a_ids),
    }


def collate(batch, pad_token_id=0, pad_side="right"):
    import torch
    L = max(len(x["input_ids"]) for x in batch)
    ids, lbl, am, pos = [], [], [], []
    for x in batch:
        p = L - len(x["input_ids"])
        if pad_side == "right":
            ids.append(x["input_ids"] + [pad_token_id] * p)
            lbl.append(x["labels"] + [-100] * p)
            am.append(x["attention_mask"] + [0] * p)
        else:  # left padding keeps generation positions contiguous
            ids.append([pad_token_id] * p + x["input_ids"])
            lbl.append([-100] * p + x["labels"])
            am.append([0] * p + x["attention_mask"])
        pos.append(x["answer_start"] + (p if pad_side == "left" else 0))
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(lbl, dtype=torch.long),
        "attention_mask": torch.tensor(am, dtype=torch.long),
        "answer_start": torch.tensor(pos, dtype=torch.long),
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
