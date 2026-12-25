
import json
import re
import time
import math

from .config import LLM_MODEL, PRICE_IN, PRICE_OUT

_client = None


def client():
    global _client

    if _client is None:
        from google import genai
        from google.genai import types

        _client = genai.Client(
            http_options=types.HttpOptions(
                timeout=80000,
                retry_options=types.HttpRetryOptions(
                    attempts=1
                )
            )
        )

    return _client


def llm(system, user, model=LLM_MODEL, max_tokens=800):
    from google.genai import types

    for attempt in range(3):
        t0 = time.time()

        print(
            f"[LLM] {model} | Attempt {attempt + 1}/3",
            flush=True
        )

        try:
            cfg = types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,
                max_output_tokens=max_tokens,
                thinking_config=types.ThinkingConfig(
                    thinking_level="minimal"
                )
            )

            try:
                r = client().models.generate_content(
                    model=model,
                    contents=user,
                    config=cfg
                )

            except Exception as e:
                msg = str(e).lower()

                if "thinking" in msg and any(
                    s in msg for s in (
                        "unsupported",
                        "not supported",
                        "invalid",
                        "400"
                    )
                ):
                    print(
                        "[LLM] Falling back to default thinking",
                        flush=True
                    )

                    cfg.thinking_config = None
                    cfg.max_output_tokens = max_tokens + 1500

                    r = client().models.generate_content(
                        model=model,
                        contents=user,
                        config=cfg
                    )

                else:
                    raise

            print(
                f"[LLM] Completed in {time.time() - t0:.1f}s",
                flush=True
            )

            u = r.usage_metadata

            if u is None:
                return r.text or "", 0, 0

            out_tok = (
                (u.candidates_token_count or 0)
                + (getattr(u, "thoughts_token_count", 0) or 0)
            )

            return (
                r.text or "",
                u.prompt_token_count or 0,
                out_tok
            )

        except Exception as e:
            msg = str(e).lower()

            print(
                f"[LLM ERROR] {type(e).__name__}: {e}",
                flush=True
            )

            retryable = (
                isinstance(e, TimeoutError)
                or "timeout" in type(e).__name__.lower()
                or any(
                    s in msg for s in (
                        "429",
                        "503",
                        "504",
                        "deadline_exceeded",
                        "resource_exhausted",
                        "unavailable",
                        "timeout",
                        "timed out"
                    )
                )
            )

            if (
                attempt == 2
                or not retryable
                or "perday" in msg
            ):
                raise

            if "429" in msg:
                match = re.search(r"please retry in ([\d.]+)s", msg)
                wait = math.ceil(float(match.group(1))) + 1 if match else 60
            else:
                wait = 2 ** (attempt + 1)

            print(
                f"[LLM] Retrying in {wait}s...",
                flush=True
            )

            time.sleep(wait)


def cost(i, o):
    return i * PRICE_IN / 1e6 + o * PRICE_OUT / 1e6


def parse_json(text):
    text = re.sub(
        r"^```(?:json)?|```$",
        "",
        text.strip(),
        flags=re.M
    ).strip()

    m = re.search(r"\{.*\}", text, re.S)

    try:
        return json.loads(m.group(0)) if m else {}

    except json.JSONDecodeError:
        return {}


REWRITE_SYS = (
    "Rewrite the user's question as a short standalone "
    "search query for Indian financial regulations. "
    "Expand abbreviations and use formal regulatory terms, "
    "but do NOT add regulator names, document names "
    "or any facts not in the question. "
    "Output only the query, one line."
)


def rewrite(q):
    t, i, o = llm(
        REWRITE_SYS,
        q,
        max_tokens=80
    )

    rewritten = t.strip().split("\n")[0]

    return rewritten or q, i, o


ANSWER_SYS = """You answer questions about Indian financial regulations using ONLY the numbered context passages.
Respond with JSON only:
{"answer": "...", "citations": [{"n": 1, "quote": "..."}]}
Rules:
- Every claim must be supported by a passage. Each citation 'quote' must be copied VERBATIM from passage n (one or two sentences).
- If the passages do not contain the answer, respond exactly: {"answer": "NOT_FOUND", "citations": []}
- Do not use outside knowledge. Do not guess."""


def build_context(hits):
    return "\n\n".join(
        f"[{n}] ({h['title']}; "
        f"section: {h['section'] or 'n/a'}; "
        f"pages {h['page_start']}-{h['page_end']})\n"
        f"{h['text']}"
        for n, h in enumerate(hits, 1)
    )


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def answer(question, hits):
    t, i, o = llm(
        ANSWER_SYS,
        f"Context:\n{build_context(hits)}"
        f"\n\nQuestion: {question}",
        max_tokens=900
    )

    j = parse_json(t)

    ans = (j.get("answer") or "").strip()

    found = bool(ans) and "NOT_FOUND" not in ans

    cites = []

    for c in j.get("citations", []) if found else []:
        n = c.get("n")

        if not isinstance(n, int) or not 1 <= n <= len(hits):
            continue

        h = hits[n - 1]
        q = c.get("quote", "")

        cites.append({
            "doc": h["doc_id"],
            "title": h["title"],
            "section": h["section"],
            "pages": [
                h["page_start"],
                h["page_end"]
            ],
            "quote": q,
            "verified": bool(q) and norm(q) in norm(h["text"])
        })

    if found and not any(c["verified"] for c in cites):
        found = False
        ans = "NOT_FOUND"

    return {
        "answer": ans,
        "found": found,
        "citations": cites
    }, i, o
