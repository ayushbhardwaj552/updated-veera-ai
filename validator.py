import re


class ResponseValidator:
    MAX_BODY_CHARS = 320
    PREAMBLE_RE = re.compile(
        r"^\s*(?:hi there|hello there|hope you are well|i hope you are doing well|i hope this message finds you well|greetings)[,\.!]?\s*",
        re.IGNORECASE,
    )
    URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    CTA_RE = re.compile(
        r"((?:Reply\s+(?:YES|1|CONFIRM|RESCHEDULE|with|1 for)[^.?!]*[.?!]?|(?:Want|Would you|Should|Can|Which|What)[^.?!]*\?\s*))$",
        re.IGNORECASE,
    )
    SENTENCE_SPLIT_RE = re.compile(
        r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bProf)(?<!\bvs)(?<!\bRs)(?<!\bp)(?<=[.!?])\s+"
    )
    RAW_DECIMAL_RATE_RE = re.compile(
        r"\b0\.(\d{1,3})\s+(CTR|trial[- ]to[- ]paid|repeat(?: rate|s| customer)?|retention|churn)\b",
        re.IGNORECASE,
    )
    TOKEN_CLEANUPS = (
        (re.compile(r"\bNoned\b"), ""),
        (re.compile(r"\bdiner views\b", re.IGNORECASE), "views"),
        (re.compile(r"\bclinic views\b", re.IGNORECASE), "views"),
        (re.compile(r"\bsalon views\b", re.IGNORECASE), "views"),
        (re.compile(r"\bstudio views\b", re.IGNORECASE), "views"),
        (re.compile(r"\bstore views\b", re.IGNORECASE), "views"),
        (re.compile(r"\bGBP-unverified\b"), "unverified listing"),
        (re.compile(r"\bGBP\b"), "listing"),
        (re.compile(r"\bcurious_ask_due\b"), "weekly check-in"),
        (re.compile(r"\bchronic_rx_count\b", re.IGNORECASE), "chronic-Rx patients"),
        (re.compile(r"\bcoach_support\b", re.IGNORECASE), "coach support"),
        (re.compile(r"\bgentle_treatment\b", re.IGNORECASE), "gentle care"),
        (re.compile(r"\s*;\s*;+\s*"), "; "),
        (re.compile(r"\.\s*;+\s*"), ". "),
    )

    def sanitize_text(self, text: str) -> str:
        cleaned = self.URL_RE.sub("", self.PREAMBLE_RE.sub("", str(text or ""))).strip()
        cleaned = self.RAW_DECIMAL_RATE_RE.sub(
            lambda m: f"{float('0.' + m.group(1)) * 100:g}% {m.group(2)}",
            cleaned,
        )
        for pattern, repl in self.TOKEN_CLEANUPS:
            cleaned = pattern.sub(repl, cleaned)
        cleaned = " ".join(cleaned.split())
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
        return cleaned.strip()

    def enforce_rubric(self, llm_response: dict, category: dict) -> dict:
        response = dict(llm_response or {})
        body = response.get("body")
        if not isinstance(body, str):
            body = "" if body is None else str(body)

        cleaned = self.sanitize_text(body)
        response["body"] = self.clamp_body(cleaned)
        return response

    def normalize_action(self, action: dict) -> dict:
        response = dict(action or {})
        if response.get("action") == "send" or (response.get("action") is None and response.get("body") is not None):
            response["action"] = "send"
            cleaned = self.sanitize_text(str(response.get("body") or ""))
            response["body"] = self.clamp_body(cleaned)
            response["cta"] = str(response.get("cta") or "open_ended")
            response["rationale"] = str(response.get("rationale") or "Normalized outbound action.")
        return response

    def clamp_body(self, body: str, limit: int | None = None) -> str:
        """Clamp message text to MAX_BODY_CHARS cleanly on sentence/word boundaries while preserving the CTA."""
        max_chars = limit or self.MAX_BODY_CHARS
        text = self.sanitize_text(body)
        if len(text) <= max_chars:
            return text

        cta_match = self.CTA_RE.search(text)
        cta = cta_match.group(1).strip() if cta_match else ""
        body_head = text[: cta_match.start()].strip() if cta_match else text

        if cta and len(cta) < max_chars - 20 and body_head:
            budget = max_chars - len(cta) - 1
            sentences = self.SENTENCE_SPLIT_RE.split(body_head)
            kept: list[str] = []
            for sent in sentences:
                candidate = " ".join(kept + [sent]).strip()
                if len(candidate) <= budget:
                    kept.append(sent)
                else:
                    break
            if kept:
                return f"{' '.join(kept).strip()} {cta}"[:max_chars]

        # Drop trailing whole sentences cleanly first so we never cut mid-sentence
        sentences = self.SENTENCE_SPLIT_RE.split(text)
        kept = []
        for sent in sentences:
            candidate = " ".join(kept + [sent]).strip()
            if len(candidate) <= max_chars:
                kept.append(sent)
            else:
                break
        if kept and (len(" ".join(kept)) >= max_chars // 2 or not cta):
            return " ".join(kept).strip()

        # Single long sentence fallback: trim cleanly at a word boundary and end on punctuation
        if cta and len(cta) < max_chars - 15:
            budget = max_chars - len(cta) - 2
            clipped = body_head[: max(1, budget)].rsplit(" ", 1)[0].rstrip(" ,;:-.")
            if clipped:
                return f"{clipped}. {cta}"[:max_chars]
        clipped = text[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:-.")
        return (clipped + ".") if clipped else text[:max_chars]
