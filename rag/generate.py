import json, os, re, time

from .config import LLM_MODEL, PRICE_IN, PRICE_OUT

_client = None


def client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client()   # reads GEMINI_API_KEY from the environment
    return _client


def llm(system, user, model=LLM_MODEL, max_tokens=800):
    """Returns (text, input_tokens, output_tokens)."""
    from google.genai import types

    def call(cfg):
        return client().models.generate_content(model=model, contents=user, config=cfg)

    for attempt in range(5):
        try:
            try:   # turn off "thinking" tokens where the model allows it (faster, cheaper)
                cfg = types.GenerateContentConfig(
                    system_instruction=system, temperature=0, max_output_tokens=max_tokens + 1500,
                    thinking_config=types.ThinkingConfig(thinking_budget=0))
                r = call(cfg)
            except Exception as e:
                if any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    raise
                cfg = types.GenerateContentConfig(
                    system_instruction=system, temperature=0, max_output_tokens=max_tokens + 1500)
                r = call(cfg)
            break
        except Exception as e:   # retry on rate limits / overload
            if attempt == 4 or "PerDay" in str(e) or not any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                raise
            time.sleep(5 * 2 ** attempt)
    u = r.usage_metadata
    out_tok = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return (r.text or ""), (u.prompt_token_count or 0), out_tok


def cost(i, o):
    return i * PRICE_IN / 1e6 + o * PRICE_OUT / 1e6


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


REWRITE_SYS = ("Rewrite the user's question as a short standalone search query for Indian financial regulations. "
               "Expand abbreviations and use formal regulatory terms, but do NOT add regulator names, document names "
               "or any facts not in the question. Output only the query, one line.")


def rewrite(q):
    t, i, o = llm(REWRITE_SYS, q, max_tokens=80)
    return t.strip().split("\n")[0], i, o


ANSWER_SYS = """You answer questions about Indian financial regulations using ONLY the numbered context passages.
Respond with JSON only:
{"answer": "...", "citations": [{"n": 1, "quote": "..."}]}
Rules:
- Every claim must be supported by a passage. Each citation 'quote' must be copied VERBATIM from passage n (one or two sentences).
- If the passages do not contain the answer, respond exactly: {"answer": "NOT_FOUND", "citations": []}
- Do not use outside knowledge. Do not guess."""


def build_context(hits):
    return "\n\n".join(
        f"[{n}] ({h['title']}; section: {h['section'] or 'n/a'}; pages {h['page_start']}-{h['page_end']})\n{h['text']}"
        for n, h in enumerate(hits, 1))


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def answer(question, hits):
    t, i, o = llm(ANSWER_SYS, f"Context:\n{build_context(hits)}\n\nQuestion: {question}", max_tokens=900)
    j = parse_json(t)
    ans = (j.get("answer") or "").strip()
    found = bool(ans) and "NOT_FOUND" not in ans
    cites = []
    for c in j.get("citations", []) if found else []:
        n = c.get("n")
        if not isinstance(n, int) or not 1 <= n <= len(hits):
            continue
        h, q = hits[n - 1], c.get("quote", "")
        cites.append({"doc": h["doc_id"], "title": h["title"], "section": h["section"],
                      "pages": [h["page_start"], h["page_end"]], "quote": q,
                      "verified": bool(q) and norm(q) in norm(h["text"])})
    if found and not any(c["verified"] for c in cites):   # no verifiable quote => do not trust the answer
        found, ans = False, "NOT_FOUND"
    return {"answer": ans, "found": found, "citations": cites}, i, o