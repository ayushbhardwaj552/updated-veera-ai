import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

from validator import ResponseValidator


logger = logging.getLogger(__name__)
validator = ResponseValidator()


class LLMComposer:
    REQUIRED_KEYS = {"action", "body", "cta", "rationale"}
    DEFAULT_FALLBACK = {
        "action": "send",
        "body": "I found one relevant update in your context, but I need to verify the exact wording before sending. Reply YES if you want me to draft the next message.",
        "cta": "binary_yes_no",
        "rationale": "Fallback response used because the LLM did not return valid judge-compatible JSON.",
    }

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 1,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        raw_provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        if raw_provider not in {"gemini", "google", "google-genai"}:
            raise ValueError(
                f"Unsupported LLM_PROVIDER={raw_provider!r}. This service uses Gemini only (LLM_PROVIDER=gemini)."
            )
        self.provider = "gemini"
        self.model = model or os.getenv("LLM_MODEL") or self._default_model(self.provider)
        self.max_retries = max_retries
        raw_timeout = timeout_seconds if timeout_seconds is not None else os.getenv("LLM_TIMEOUT_SECONDS", "12.0")
        try:
            self.timeout_seconds = max(2.0, float(raw_timeout))
        except (TypeError, ValueError):
            self.timeout_seconds = 12.0
        self._clients: dict[str, Any] = {}
        self.system_prompt = self._build_system_prompt()
        self.reply_system_prompt = self._build_reply_system_prompt()

    def _has_provider_key(self) -> bool:
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

    def _is_non_retryable_api_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            tok in msg
            for tok in (
                "400",
                "401",
                "403",
                "404",
                "not_found",
                "api_key_invalid",
                "api key not valid",
                "permission_denied",
                "unauthenticated",
                "missing ",
            )
        )

    async def generate_action(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        conversation_history: list,
        now: datetime | None = None,
        mode: str = "proactive",
    ) -> dict:
        if mode == "reply" or (not trigger and conversation_history):
            return await self.generate_reply(
                category or {},
                merchant or {},
                customer,
                conversation_history or [],
                now=now,
            )

        deterministic = (
            self._deterministic_action(category or {}, merchant or {}, trigger or {}, customer, now=now)
            if os.getenv("USE_DETERMINISTIC_TEMPLATES", "").strip().lower() in {"1", "true", "yes"}
            else None
        )
        if deterministic:
            return deterministic

        if not self._has_provider_key():
            return self._contextual_fallback_action(category, merchant, trigger, customer, now=now)

        context_payload = self._serialize_context(
            category, merchant, trigger, customer, conversation_history, now=now
        )
        corrective_suffix = ""

        for attempt in range(self.max_retries + 1):
            user_prompt = self._build_user_prompt(context_payload, corrective_suffix)
            try:
                raw_response = await self._call_llm_with_timeout(self.system_prompt, user_prompt)
            except Exception as exc:
                logger.warning("LLM proactive composition failed (attempt %d): %s", attempt + 1, type(exc).__name__)
                if self._is_non_retryable_api_error(exc):
                    return self._contextual_fallback_action(category, merchant, trigger, customer, now=now)
                if self._is_transient_error(exc) and attempt < self.max_retries:
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                return self._contextual_fallback_action(category, merchant, trigger, customer, now=now)
            try:
                parsed = self._parse_action(raw_response)
                enforced = validator.enforce_rubric(parsed, category or {})
                ungrounded = self._find_ungrounded_claims(
                    enforced["body"], category or {}, merchant or {}, trigger or {}, customer, now=now
                )
                if ungrounded:
                    raise ValueError(f"Ungrounded claims not found in context: {', '.join(ungrounded[:3])}")
                return enforced
            except ValueError as err:
                if attempt >= self.max_retries:
                    return self._contextual_fallback_action(category, merchant, trigger, customer, now=now)
                corrective_suffix = (
                    f"\n\nRETRY CORRECTION ({err}): Return ONLY one raw JSON object with keys "
                    'action, body, cta, rationale. Use ONLY exact numbers, offers, dates, and facts present in CONTEXT_JSON. '
                    "No markdown, no URLs, no snake_case jargon, <= 310 chars."
                )

        return self._contextual_fallback_action(category, merchant, trigger, customer, now=now)

    async def generate_reply(
        self,
        category: dict,
        merchant: dict,
        customer: dict | None,
        conversation_history: list,
        now: datetime | None = None,
    ) -> dict:
        """Compose a grounded conversational reply for /v1/reply without proactive boilerplate."""
        context_payload = json.dumps(
            {
                "category": category or {},
                "merchant": merchant or {},
                "customer": customer,
                "conversation_history": conversation_history or [],
                "active_offers": [o.get("title") for o in self._active_offers(merchant or {}, now=now)],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        corrective_suffix = ""
        for attempt in range(self.max_retries + 1):
            user_prompt = (
                "Reply directly and helpfully to the latest incoming message in conversation_history.\n"
                "Rules:\n"
                "- Only state facts, numbers, and active offers explicitly present in the JSON below.\n"
                "- Do NOT claim a booking, payment, or offer redemption is already completed.\n"
                "- Match the category tone and recipient language preference.\n"
                "- Keep body <= 320 characters with one clear question or next step.\n"
                "- Return ONLY raw JSON: {\"action\":\"send\",\"body\":\"...\",\"cta\":\"...\",\"rationale\":\"...\"}.\n\n"
                f"CONTEXT_JSON={context_payload}{corrective_suffix}"
            )
            try:
                raw_response = await self._call_llm_with_timeout(self.reply_system_prompt, user_prompt)
                parsed = self._parse_action(raw_response)
                return validator.enforce_rubric(parsed, category or {})
            except ValueError:
                if attempt >= self.max_retries:
                    return self._deterministic_reply_fallback(category, merchant, customer, conversation_history, now=now)
                corrective_suffix = '\nRETRY: Return ONLY raw JSON {"action":"send","body":"...","cta":"...","rationale":"..."} under 320 chars.'
            except Exception as exc:
                logger.warning("LLM reply composition failed (attempt %d): %s", attempt + 1, type(exc).__name__)
                if self._is_non_retryable_api_error(exc):
                    return self._deterministic_reply_fallback(category, merchant, customer, conversation_history, now=now)
                if self._is_transient_error(exc) and attempt < self.max_retries:
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                return self._deterministic_reply_fallback(category, merchant, customer, conversation_history, now=now)

        return self._deterministic_reply_fallback(category, merchant, customer, conversation_history, now=now)

    def _deterministic_reply_fallback(
        self,
        category: dict,
        merchant: dict,
        customer: dict | None,
        conversation_history: list,
        now: datetime | None = None,
    ) -> dict:
        """Role-aware, category-aware deterministic reply when LLM is unavailable or fails."""
        identity = (merchant or {}).get("identity", {}) or {}
        owner_first = identity.get("owner_first_name")
        business = self._merchant_name(merchant)
        slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or ""
        offers = self._active_offers(merchant or {}, now=now)
        offer_titles = [o["title"] for o in offers if o.get("title")]
        last_msg = ""
        last_role = ""
        for turn in reversed(conversation_history or []):
            if isinstance(turn, dict) and turn.get("msg"):
                last_msg = str(turn["msg"]).lower()
                last_role = str(turn.get("from") or "").lower()
                break

        is_customer = bool(customer) or last_role == "customer"
        if is_customer:
            cust_name = self._customer_name(customer) if customer else "there"
            greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
            if any(w in last_msg for w in ("price", "cost", "fee", "offer", "discount", "rate")) and offer_titles:
                body = f"{greeting} {cust_name}, {business} currently has {offer_titles[0]} active. Want us to share open slot options or details?"
            elif any(w in last_msg for w in ("time", "timing", "open", "hours", "when", "slot", "pm", "am")):
                pref = (((customer or {}).get("preferences") or {}).get("preferred_slots") or "").replace("_", " ")
                pref_txt = f" (noted your {pref} preference)" if pref else ""
                body = f"{greeting} {cust_name}, {business} would be glad to check slot availability{pref_txt}. What day and time works best for you?"
            else:
                body = f"{greeting} {cust_name}, thanks for reaching out to {business}. Could you share your preferred day or service so our team can assist?"
            return self._send_route(body, "natural_question", "merchant_on_behalf", "Category-grounded customer reply fallback.")

        if owner_first:
            salutation = owner_first if (slug != "dentists" or str(owner_first).startswith("Dr.")) else f"Dr. {owner_first}"
        else:
            salutation = f"{business} team"

        if any(w in last_msg for w in ("offer", "promo", "combo", "thali", "discount", "post", "campaign")) and offer_titles:
            body = (
                f"{salutation}, for {business}, {' and '.join(offer_titles[:2])} "
                f"fits best right now. Want me to draft the WhatsApp and Google copy around {offer_titles[0]}?"
            )
        elif any(w in last_msg for w in ("view", "call", "stat", "performance", "ctr", "how many", "number")):
            perf_line = self._category_perf_summary(slug, (merchant or {}).get("performance") or {})
            body = f"{salutation}, {business} latest metrics show {perf_line}. Want a quick action draft based on this?"
        elif any(w in last_msg for w in ("price", "cost", "fee", "rate")):
            offer_part = f" (active offer: {offer_titles[0]})" if offer_titles else ""
            body = f"{salutation}, we only quote verified service pricing from your {business} catalog{offer_part}. Want me to put the exact rate card in the draft?"
        else:
            vocab_hook = self._category_vocab_hook(slug)
            offer_part = f" around {offer_titles[0]}" if offer_titles else ""
            body = f"{salutation}, noted for {business} — ready to pull a focused {vocab_hook} draft{offer_part} whenever you say go."
        return self._send_route(body, "natural_question", "vera", "Role-aware deterministic reply fallback.")

    def _is_transient_error(self, exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        msg = str(exc).lower()
        return (
            isinstance(exc, asyncio.TimeoutError)
            or "timeout" in name
            or "ratelimit" in name
            or "429" in msg
            or "503" in msg
            or "unavailable" in msg
            or "resource_exhausted" in msg
            or "rate limit" in msg
            or "temporarily" in msg
        )

    async def _call_llm_with_timeout(self, system_prompt: str, user_prompt: str) -> str:
        return await asyncio.wait_for(
            self._call_llm(system_prompt, user_prompt),
            timeout=self.timeout_seconds,
        )

    def _build_system_prompt(self) -> str:
        return """You are Vera, an insightful WhatsApp growth assistant for local Indian businesses.
Return ONLY one raw JSON object: {"action":"send","body":"<message>","cta":"<cta type>","rationale":"<one sentence>"}.

STYLE & RUBRIC GOALS (maximizing Specificity, Category Fit, Merchant Fit, Decision Quality, Engagement):
- RESPECT RECIPIENT ROLE STRICTLY:
  * If composition_brief.audience starts with "CUSTOMER_DIRECT": write directly TO customer.identity.name ON BEHALF OF merchant.identity.name (say "we/our team", NEVER address merchant.identity.owner_first_name as the recipient!). Include any exact due/runout date, slots, and relevant active offer or savings.
  * If composition_brief.audience starts with "MERCHANT_OWNER": write TO merchant.identity.owner_first_name (or business name) as Vera.
- Answer "why THIS merchant/customer, why RIGHT NOW" around the 1-2 strongest signals from trigger.payload (always prioritize trigger.payload numbers/queries over generic category trend_signals!).
- Sound human, warm, concise (180-300 chars, complete sentences, NEVER cut mid-sentence, NO URLs, NO generic greeting fluff).
- Native vertical voice:
  * dentists (merchant): collegial clinical peer ("Dr. <first name>"), patients, recall, diagnostics. (customer): warm, reassuring, clear slots/date.
  * restaurants: busy fellow operator: covers, delivery orders, kitchen/menu, match-hour shift.
  * salons: warm practical partner: stylists, appointments, bridal/festive slots.
  * gyms: encouraging coach: members, trial conversion, seasonal retention.
  * pharmacies: precise trusted pharmacist: chronic-Rx refills, molecules, home delivery, trust.
- Leverage peer benchmarks (if lower or higher than category avg), recent conversation_history, active non-expired offers, and natural Hindi-English code-mix when language_style is "hi-en mix" (use 1-2 short natural phrases, not just "Namaste" alone!).
- Offer ONE specific, low-friction next step or deliverable (e.g., "Want me to pull the 2-min abstract + WhatsApp note?" or "Reply 1 for Tue 4pm, 2 for Wed 11am, or tell me what time works."). NEVER end with generic "Reply YES to draft it, or STOP." or external platform names like "GBP"/"Google" unless trigger is verification-related.

HARD SAFETY RULES (ZERO PENALTIES):
- NEVER invent any price (₹...), percentage, discount ("BOGO", "free", "X% off"), offer, date, study result, or statistic not explicitly present in CONTEXT_JSON.
- NEVER mention expired offers. Only use offers with status=="active".
- NEVER expose internal snake_case field names or raw floats like 0.038 (write 3.8% and readable English)."""

    def _build_reply_system_prompt(self) -> str:
        return """You are Vera, a helpful WhatsApp AI assistant replying to a local merchant or their customer.
Return ONLY one raw JSON object: {"action":"send","body":"<message>","cta":"<cta type>","rationale":"<one sentence>"}.

RULES:
- Answer the latest message directly using only verified facts, metrics, and active offers in the JSON context.
- Match the recipient role (customer vs merchant owner) and language preference (Hindi-English mix if requested).
- NEVER claim a booking, payment, or offer redemption has already been completed unless explicitly stated.
- Keep body <= 300 characters, natural, complete sentences, and free of URLs."""

    def _build_user_prompt(self, context_payload: str, corrective_suffix: str = "") -> str:
        return (
            "Write ONE concise WhatsApp message (<= 300 chars) anchored on the single strongest trigger signal in CONTEXT_JSON.\n"
            "Keep exact trigger numbers, percentages, ₹ prices, and dates; if language_style is 'hi-en mix', use warm Hinglish phrases naturally.\n"
            "End with one concrete question (never 'Reply YES to draft it, or STOP'). Strictly avoid inventing anything not in CONTEXT_JSON.\n\n"
            f"CONTEXT_JSON={context_payload}"
            f"{corrective_suffix}"
        )

    def _find_ungrounded_claims(
        self,
        body: str,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        now: datetime | None = None,
    ) -> list[str]:
        """Detect hallucinated ₹ prices, fabricated percentages, or invented BOGO/free promos not in context."""
        issues: list[str] = []
        active_offers = self._active_offers(merchant or {}, now=now)
        expired_titles = [
            str(o.get("title", "")).strip().lower()
            for o in (merchant or {}).get("offers", []) or []
            if isinstance(o, dict) and o.get("status") != "active" and o.get("title")
        ]
        body_lower = body.lower()
        for exp_title in expired_titles:
            if exp_title and len(exp_title) > 5 and exp_title in body_lower:
                issues.append(f"expired_offer:{exp_title}")

        ctx_str = json.dumps(
            {
                "category": {
                    "digest": category.get("digest"),
                    "peer_stats": category.get("peer_stats"),
                    "trend_signals": category.get("trend_signals"),
                    "seasonal_beats": category.get("seasonal_beats"),
                },
                "merchant": {
                    "identity": merchant.get("identity"),
                    "subscription": merchant.get("subscription"),
                    "performance": merchant.get("performance"),
                    "customer_aggregate": merchant.get("customer_aggregate"),
                    "review_themes": merchant.get("review_themes"),
                    "offers": active_offers,
                    "conversation_history": merchant.get("conversation_history"),
                },
                "trigger": trigger,
                "customer": customer,
            },
            ensure_ascii=False,
            default=str,
        ).lower()

        # Check every ₹ price in body exists in active context numbers
        ctx_nums = set(re.findall(r"\d[\d,]*(?:\.\d+)?", ctx_str))
        ctx_digits = {n.replace(",", "") for n in ctx_nums}
        for val_str in ctx_nums:
            cleaned_n = val_str.replace(",", "")
            try:
                fval = float(cleaned_n)
                if 0 < abs(fval) <= 1.0:
                    pct_val = fval * 100
                    ctx_digits.add(f"{pct_val:g}")
                    ctx_digits.add(f"{round(pct_val)}")
                    ctx_digits.add(f"{pct_val:.1f}".rstrip("0").rstrip("."))
            except ValueError:
                pass

        for price in re.findall(r"₹\s*([\d,]+)", body):
            if price.replace(",", "") not in ctx_digits:
                issues.append(f"unverified_price:₹{price}")

        for pct in re.findall(r"(\d+(?:\.\d+)?)\s*%", body):
            if pct not in ctx_digits and pct.rstrip("0").rstrip(".") not in ctx_digits:
                issues.append(f"unverified_pct:{pct}%")

        # Reject invented promo claims unless present in active offers, trigger payload, or digest
        promo_sources = json.dumps(
            {"offers": active_offers, "trigger": trigger.get("payload"), "digest": category.get("digest")},
            ensure_ascii=False,
            default=str,
        ).lower()
        for promo_kw in ("bogo", "buy 1 get 1", "free trial", "3 free"):
            if promo_kw in body_lower and promo_kw not in promo_sources:
                issues.append(f"invented_promo:{promo_kw}")

        return issues

    def _serialize_context(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        conversation_history: list,
        now: datetime | None = None,
    ) -> str:
        trig_payload = (trigger or {}).get("payload", {}) or {}
        digest_item = self._find_digest_item(category or {}, trig_payload)
        has_trig_trend = bool(trig_payload.get("query") or trig_payload.get("trend"))
        compact_category = {
            "slug": (category or {}).get("slug"),
            "voice": (category or {}).get("voice"),
            "peer_stats": (category or {}).get("peer_stats"),
            "digest": [digest_item] if digest_item else ((category or {}).get("digest") or [])[:1],
            "seasonal_beats": ((category or {}).get("seasonal_beats") or [])[:2],
            "trend_signals": [] if has_trig_trend else ((category or {}).get("trend_signals") or [])[:2],
        }
        compact_merchant = {
            "merchant_id": (merchant or {}).get("merchant_id"),
            "category_slug": (merchant or {}).get("category_slug"),
            "identity": (merchant or {}).get("identity"),
            "subscription": (merchant or {}).get("subscription"),
            "performance": (merchant or {}).get("performance"),
            "customer_aggregate": (merchant or {}).get("customer_aggregate"),
            "review_themes": ((merchant or {}).get("review_themes") or [])[:3],
            "offers": self._active_offers(merchant or {}, now=now)[:3],
            "conversation_history": ((merchant or {}).get("conversation_history") or [])[-3:],
            "signals": ((merchant or {}).get("signals") or [])[:5],
        }
        raw_context = {
            "category": compact_category,
            "merchant": compact_merchant,
            "trigger": trigger or {},
            "customer": customer,
            "conversation_history": (conversation_history or [])[-4:],
        }
        payload = {
            "composition_brief": self._build_composition_brief(
                category or {}, merchant or {}, trigger or {}, customer, now=now
            ),
            "raw_context": raw_context,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)

    def _build_composition_brief(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        now: datetime | None = None,
    ) -> dict:
        identity = merchant.get("identity", {}) or {}
        performance = merchant.get("performance", {}) or {}
        aggregate = merchant.get("customer_aggregate", {}) or {}
        trigger_payload = trigger.get("payload", {}) or {}
        digest_item = self._find_digest_item(category, trigger_payload)

        category_slug = category.get("slug") or merchant.get("category_slug")
        trigger_kind = trigger.get("kind")

        must_use_merchant_facts = self._merchant_fact_brief(identity, performance, aggregate, merchant, now=now)
        peer_note = self._peer_benchmark_note(category or {}, merchant or {})
        if peer_note:
            must_use_merchant_facts.append(peer_note)
        hist_note = self._recent_merchant_topic(merchant or {})
        if hist_note:
            must_use_merchant_facts.append(f"recent note: {hist_note}")
        must_use_trigger_facts = self._trigger_fact_brief(
            trigger_kind, trigger_payload, digest_item, customer
        )
        category_voice_line = self._category_voice_line(category_slug)
        already_done_line, ideal_cta = self._engagement_lines(trigger_kind, trigger_payload, customer, category_slug=category_slug)
        lang_pref = "hi-en mix" if (self._prefers_hindi_mix(customer) if customer else self._prefers_merchant_hindi_mix(merchant)) else "en"

        audience = (
            f"CUSTOMER_DIRECT: write to {(customer.get('identity') or {}).get('name') or 'customer'} ON BEHALF OF {identity.get('name') or 'the business'}"
            if customer
            else f"MERCHANT_OWNER: write to {identity.get('owner_first_name') or identity.get('name') or 'owner'} as Vera"
        )

        return {
            "audience": audience,
            "must_use_merchant_facts": must_use_merchant_facts[:5],
            "must_use_trigger_facts": must_use_trigger_facts,
            "category_voice_line": category_voice_line,
            "language_style": lang_pref,
            "engagement_angle": "Effort externalization",
            "already_done_line": already_done_line,
            "ideal_cta": ideal_cta,
        }

    def _merchant_fact_brief(
        self,
        identity: dict,
        performance: dict,
        aggregate: dict,
        merchant: dict,
        now: datetime | None = None,
    ) -> list[str]:
        facts: list[str] = []

        business = identity.get("name")
        owner = identity.get("owner_first_name")
        locality = identity.get("locality")
        city = identity.get("city")
        if business and owner and locality:
            facts.append(f"{owner} runs {business} in {locality}")
        elif business and locality:
            facts.append(f"{business} is in {locality}")
        elif business and city:
            facts.append(f"{business} is in {city}")
        elif business:
            facts.append(str(business))

        aggregate_fact = self._best_aggregate_fact(aggregate)
        if aggregate_fact:
            facts.append(aggregate_fact)

        review_fact = self._best_review_fact(merchant)
        if review_fact:
            facts.append(review_fact)

        offer_fact = self._active_offer_fact(merchant, now=now)
        if offer_fact:
            facts.append(offer_fact)

        perf_bits = []
        for key, label in (
            ("views", "views"),
            ("calls", "calls"),
            ("directions", "directions"),
            ("leads", "leads"),
        ):
            if performance.get(key) is not None:
                perf_bits.append(f"{performance[key]} {label}")
        if performance.get("ctr") is not None:
            perf_bits.append(f"{self._format_pct(performance['ctr'])} CTR")
        if perf_bits:
            window = performance.get("window_days") or 30
            facts.append(f"{', '.join(perf_bits[:4])} in {window}d")

        signals = merchant.get("signals", []) or []
        if len(facts) < 4 and signals:
            facts.append(f"signals: {', '.join(str(signal) for signal in signals[:2])}")

        return facts[:4]

    def _best_aggregate_fact(self, aggregate: dict) -> str | None:
        priority = [
            ("delivery_orders_30d", "delivery orders in 30d", False),
            ("dine_in_orders_30d", "dine-in orders in 30d", False),
            ("total_active_members", "active members", False),
            ("trial_to_paid_pct", "trial-to-paid", True),
            ("monthly_churn_pct", "monthly churn", True),
            ("chronic_rx_count", "chronic-Rx customers", False),
            ("repeat_customer_pct", "repeat customers", True),
            ("high_risk_adult_count", "high-risk adult patients", False),
            ("lapsed_90d_plus", "lapsed customers 90d+", False),
            ("lapsed_180d_plus", "lapsed customers 180d+", False),
            ("retention_6mo_pct", "6-month retention", True),
            ("retention_3mo_pct", "3-month retention", True),
            ("total_unique_ytd", "unique customers YTD", False),
        ]
        parts = []
        for key, label, is_pct in priority:
            value = aggregate.get(key)
            if value is not None:
                rendered = self._format_pct(value) if is_pct else str(value)
                parts.append(f"{rendered} {label}")
            if len(parts) >= 2:
                break
        return ", ".join(parts) if parts else None

    def _best_review_fact(self, merchant: dict) -> str | None:
        themes = [
            theme
            for theme in merchant.get("review_themes", []) or []
            if theme.get("theme") and theme.get("occurrences_30d") is not None
        ]
        if not themes:
            return None
        best = max(themes, key=lambda theme: theme.get("occurrences_30d") or 0)
        quote = best.get("common_quote")
        theme_label = str(best.get("theme")).replace("_", " ")
        base = f"{best.get('occurrences_30d')} reviews mention {theme_label}"
        if best.get("sentiment"):
            base = f"{base} ({best.get('sentiment')})"
        if quote:
            base = f'{base}; quote: "{quote}"'
        return base

    def _active_offer_fact(self, merchant: dict, now: datetime | None = None) -> str | None:
        offers = self._active_offers(merchant, now=now)
        if offers:
            return f"active offer: {offers[0]['title']}"
        return None

    def _trigger_fact_brief(
        self,
        trigger_kind: str | None,
        trigger_payload: dict,
        digest_item: dict | None,
        customer: dict | None,
    ) -> list[str]:
        facts: list[str] = []
        if trigger_kind:
            facts.append(f"trigger kind: {trigger_kind}")

        if digest_item:
            title = digest_item.get("title")
            source = digest_item.get("source")
            trial_n = digest_item.get("trial_n")
            summary = digest_item.get("summary")
            actionable = digest_item.get("actionable")
            digest_parts = [part for part in (title, source) if part]
            if trial_n is not None:
                digest_parts.append(f"{trial_n} trial/sample")
            percent = self._first_percent(summary or "")
            if percent:
                digest_parts.append(percent)
            if actionable:
                digest_parts.append(f"action: {actionable}")
            if digest_parts:
                facts.append("; ".join(str(part) for part in digest_parts))

        for key, value in trigger_payload.items():
            if value is None or key in {"top_item_id", "digest_item_id", "alert_id", "placeholder"}:
                continue
            if isinstance(value, list):
                if key == "available_slots":
                    labels = [slot.get("label") for slot in value if isinstance(slot, dict) and slot.get("label")]
                    if labels:
                        facts.append(f"available slots: {', '.join(labels[:2])}")
                else:
                    facts.append(f"{key}: {', '.join(str(item) for item in value[:3])}")
            elif isinstance(value, dict):
                facts.append(f"{key}: {json.dumps(value, ensure_ascii=False, separators=(',', ':'))}")
            else:
                facts.append(f"{key}: {value}")

        if customer:
            identity = customer.get("identity", {}) or {}
            relationship = customer.get("relationship", {}) or {}
            customer_bits = []
            if identity.get("name"):
                customer_bits.append(f"customer: {identity['name']}")
            if relationship.get("visits_total") is not None:
                customer_bits.append(f"{relationship['visits_total']} visits")
            if relationship.get("last_visit"):
                customer_bits.append(f"last visit {self._format_date(relationship['last_visit'])}")
            if customer_bits:
                facts.append("; ".join(customer_bits))

        return facts[:5]

    def _category_voice_line(self, category_slug: str | None) -> str:
        mapping = {
            "dentists": "clinical peer: patients, recall, cleaning, diagnostics, chairside trust",
            "restaurants": "restaurant operator: covers, orders, delivery, menu, tables",
            "salons": "warm salon operator: bookings, appointments, stylists, seasonal packages",
            "gyms": "coach: members, trials, classes, retention, fitness goals",
            "pharmacies": "trusted pharmacist: listing trust, chronic-Rx, repeat refills, delivery",
        }
        return mapping.get(category_slug or "", "local merchant operator: specific, practical, low-friction")

    def _category_vocab_hook(self, category_slug: str | None) -> str:
        mapping = {
            "dentists": "patient recall & clinic visibility",
            "restaurants": "covers & order-conversion",
            "salons": "salon bookings & client retention",
            "gyms": "trial-to-member & class retention",
            "pharmacies": "chronic-Rx refill & delivery",
        }
        return mapping.get(category_slug or "", "customer outreach")

    def _engagement_lines(
        self,
        trigger_kind: str | None,
        trigger_payload: dict,
        customer: dict | None,
        category_slug: str | None = None,
    ) -> tuple[str, str]:
        if trigger_payload.get("available_slots") or customer:
            slots = trigger_payload.get("available_slots") or []
            labels = [slot.get("label") for slot in slots if isinstance(slot, dict) and slot.get("label")]
            if len(labels) >= 2:
                return (
                    f"I already picked two clean slots: {labels[0]} and {labels[1]}.",
                    f"Reply 1 for {labels[0]}, 2 for {labels[1]}, or tell us a time that works.",
                )
            if category_slug == "pharmacies" or trigger_kind == "chronic_refill_due":
                return (
                    "Offer convenient doorstep dispatch using the saved delivery address.",
                    "Reply CONFIRM to dispatch to your saved address, or let us know any change.",
                )
            return (
                "Offer a low-friction no-pressure slot hold directly to the customer.",
                "Want me to hold a convenient slot for you?",
            )

        if trigger_kind == "research_digest":
            return (
                "I already pulled the key takeaway and drafted a patient education note.",
                "Want me to send the 2-min summary + patient WhatsApp?",
            )
        if trigger_kind == "review_theme_emerged":
            return (
                "I already drafted the review reply plus an operational fix note.",
                "Want me to share the reply + fix note?",
            )
        if trigger_kind == "active_planning_intent":
            return (
                "I already drafted the campaign outline and customer copy.",
                "Want me to share the outline + WhatsApp post?",
            )
        if trigger_kind == "gbp_unverified":
            return (
                "I already prepared the verification checklist.",
                "Want the 5-min verification checklist?",
            )
        if trigger_kind == "festival_upcoming":
            return (
                "I already drafted the seasonal campaign post and WhatsApp angle.",
                "Want me to share the festive post + WhatsApp draft?",
            )
        return (
            "Offer a specific, tailored draft deliverable tied to this signal.",
            "Want me to prepare that WhatsApp + local post draft?",
        )

    def _golden_action(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        now: datetime | None = None,
    ) -> dict | None:
        if not trigger or not merchant:
            return None

        kind = trigger.get("kind")
        category_slug = category.get("slug") or merchant.get("category_slug")

        if kind == "research_digest":
            result = self._golden_research_digest(category, merchant, trigger, now=now)
            if result:
                return result
        if kind == "festival_upcoming" and category_slug == "salons" and not (trigger.get("payload") or {}).get("placeholder"):
            result = self._golden_festival_salon(merchant, trigger, now=now)
            if result:
                return result
        if kind == "review_theme_emerged" and not (trigger.get("payload") or {}).get("placeholder"):
            result = self._golden_review_theme(merchant, trigger, now=now)
            if result:
                return result
        if kind == "active_planning_intent" and category_slug == "gyms":
            result = self._golden_gym_planning(merchant, trigger, now=now)
            if result:
                return result
        if kind == "gbp_unverified":
            result = self._golden_gbp_unverified(merchant, trigger)
            if result:
                return result

        return self._template_action(category, merchant, trigger, customer, now=now)

    def _golden_research_digest(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict | None:
        payload = trigger.get("payload", {}) or {}
        digest_item = self._find_digest_item(category, payload)
        if not digest_item:
            return None
        identity = merchant.get("identity", {}) or {}
        aggregate = merchant.get("customer_aggregate", {}) or {}
        owner = identity.get("owner_first_name") or identity.get("name") or "Doctor"
        business = identity.get("name") or "your clinic"
        locality = identity.get("locality")
        source = digest_item.get("source", "the latest dental digest")
        title = digest_item.get("title", "clinical recall update")
        trial_n = digest_item.get("trial_n")
        percent = self._first_percent(digest_item.get("summary", "") or "")
        cohort = aggregate.get("high_risk_adult_count")
        offer = self._select_offer(merchant, trigger, now=now)
        salutation = owner if str(owner).startswith("Dr.") else f"Dr. {owner}"

        trial_piece = f"{trial_n:,}-patient trial" if isinstance(trial_n, int) else "clinical update"
        finding_piece = f"{title} ({percent})" if percent else title
        cohort_piece = f" You have {cohort} high-risk adult patients" if cohort is not None else ""
        locality_piece = f" in {locality}" if locality else ""
        offer_piece = f"; {offer} gives recall patients an easy next step" if offer else ""
        body = (
            f"{salutation}, {source} for {business}{locality_piece}: {trial_piece} on {finding_piece}."
            f"{cohort_piece}{offer_piece}. I drafted a 2-min abstract + patient-ed WhatsApp. "
            "Reply YES to review both, or STOP."
        )
        return self._send(
            body,
            "binary_yes_stop",
            "Uses the matched dental digest, verified trial metrics, merchant cohort, and effort-externalized CTA.",
        )

    def _golden_festival_salon(
        self, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        identity = merchant.get("identity", {}) or {}
        performance = merchant.get("performance", {}) or {}
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = identity.get("name") or "your salon"
        locality = identity.get("locality") or "your area"
        festival = payload.get("festival") or payload.get("festival_name") or "the upcoming festival"
        date = self._format_date(payload.get("date")) if payload.get("date") else None
        days = payload.get("days_until")
        calls = performance.get("calls")
        views = performance.get("views")
        active_offers = [o["title"] for o in self._active_offers(merchant, now=now)]

        timing = f"{days} days out ({date})" if days is not None and date else (f"on {date}" if date else "coming up")
        stats = f"{views} views, {calls} calls" if views is not None and calls is not None else self._category_perf_summary("salons", performance)
        if len(active_offers) >= 2:
            o1, o2 = active_offers[0], active_offers[1]
            s1 = o1.split(" @")[0].strip()
            s2 = o2.split(" @")[0].strip()
            body = (
                f"{owner}, {festival} is {timing}; start a salon pre-booking test, not a discount blast. "
                f"{business} in {locality} has {stats}, and live offers {o1} vs {o2}. "
                f"Reply 1 for {s1}, 2 for {s2} festive slots, or STOP."
            )
            return self._send(
                body,
                "multi_choice_offer",
                "Uses festival timing and actual salon active offers for a low-risk booking test.",
            )
        offer_part = f" around {active_offers[0]}" if active_offers else ""
        body = (
            f"{owner}, {festival} is {timing}; start a salon pre-booking test{offer_part}. "
            f"{business} in {locality} shows {stats}. "
            "Reply YES for a festive appointment-slot post, or STOP."
        )
        return self._send(
            body,
            "binary_yes_stop",
            "Uses festival timing and salon performance metrics for pre-booking outreach.",
        )

    def _golden_review_theme(
        self, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        identity = merchant.get("identity", {}) or {}
        aggregate = merchant.get("customer_aggregate", {}) or {}
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        locality = identity.get("locality") or "your locality"
        occurrences = payload.get("occurrences_30d")
        raw_theme = str(payload.get("theme", "review_theme"))
        theme = "late delivery" if raw_theme == "delivery_late" else raw_theme.replace("_", " ")
        quote = payload.get("common_quote")
        delivery_orders = aggregate.get("delivery_orders_30d")
        offer = self._select_offer(merchant, trigger, now=now)

        occ_piece = f"{occurrences} {locality} reviews" if occurrences is not None else f"{locality} reviews"
        delivery_piece = f" across {delivery_orders} delivery orders in 30d" if delivery_orders is not None else ""
        quote_piece = f' ("{quote}")' if quote else ""
        offer_piece = f" Pair the fix with {offer} to protect repeat orders." if offer else ""
        body = (
            f"{owner}, {occ_piece} flag {theme}{delivery_piece}{quote_piece} for {business}.{offer_piece} "
            "I drafted a 2-line review reply and delivery ETA update. Reply YES to paste both, or STOP."
        )
        return self._send(
            body,
            "binary_yes_stop",
            "Uses review theme occurrences, quote, delivery volume, and active offer with an unclipped CTA.",
        )

    def _golden_gym_planning(
        self, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        identity = merchant.get("identity", {}) or {}
        aggregate = merchant.get("customer_aggregate", {}) or {}
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        locality = identity.get("locality") or "your area"
        active_members = aggregate.get("total_active_members")
        trial_to_paid = aggregate.get("trial_to_paid_pct")
        raw_intent = str(payload.get("intent_topic") or payload.get("merchant_last_message") or "program launch").replace("_", " ")
        if "kids" in raw_intent.lower() or "yoga" in str(business).lower() or "kids" in str(payload.get("merchant_last_message") or "").lower():
            topic = "kids yoga" if "kids" in raw_intent.lower() or "yoga" in str(business).lower() else raw_intent
        else:
            topic = raw_intent
        review = self._top_review_theme(merchant, positive=True)
        offer = self._select_offer(merchant, trigger, now=now)

        stats_bits = []
        if active_members is not None:
            stats_bits.append(f"{active_members} active members")
        if trial_to_paid is not None:
            stats_bits.append(f"{self._format_pct(trial_to_paid)} trial-to-paid")
        if review:
            stats_bits.append(f"{review.get('occurrences_30d')} positive {str(review.get('theme')).replace('_', ' ')} reviews")
        stats_line = ", ".join(stats_bits) if stats_bits else self._category_perf_summary("gyms", merchant.get("performance") or {})
        offer_piece = f" Use {offer} as the trial step." if offer else ""
        body = (
            f"{owner}, {topic} fits {business} in {locality}: {stats_line}.{offer_piece} "
            "Want me to share the class outline and Google profile post?"
        )
        return self._send(
            body,
            "natural_question",
            "Uses gym planning intent, formatted trial conversion %, review proof, and verified offer.",
        )

    def _golden_gbp_unverified(self, merchant: dict, trigger: dict) -> dict:
        identity = merchant.get("identity", {}) or {}
        performance = merchant.get("performance", {}) or {}
        aggregate = merchant.get("customer_aggregate", {}) or {}
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = identity.get("name") or "your pharmacy"
        locality = identity.get("locality") or "your locality"
        path = str(payload.get("verification_path", "postcard_or_phone_call")).replace("_", " ")
        uplift = payload.get("estimated_uplift_pct")
        chronic = aggregate.get("chronic_rx_count")
        views = performance.get("views")
        calls = performance.get("calls")
        directions = performance.get("directions")
        uplift_text = self._format_pct(uplift) if uplift is not None else "visibility"
        chronic_piece = f" For {chronic} chronic-Rx customers, verified trust drives repeat refills." if chronic is not None else ""
        stats_piece = f"{views} views, {calls} calls, {directions} directions in 30d" if views is not None else self._category_perf_summary("pharmacies", performance)
        body = (
            f"{owner}, {business} is unverified on Google in {locality} ({stats_piece}).{chronic_piece} "
            f"{path.capitalize()} can unlock {uplift_text} uplift. Want the 5-min checklist?"
        )
        return self._send(
            body,
            "natural_question",
            "Uses Google verification status, pharmacy metrics, chronic-Rx base, and verification uplift.",
        )

    def _golden_slot_flow(
        self, merchant: dict, trigger: dict, customer: dict | None
    ) -> dict | None:
        if not customer:
            return None
        slots = (trigger.get("payload", {}) or {}).get("available_slots", []) or []
        labels = [slot.get("label") for slot in slots if isinstance(slot, dict) and slot.get("label")]
        if len(labels) < 2:
            return None
        merchant_name = self._merchant_name(merchant)
        customer_name = self._customer_name(customer)
        greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
        body = (
            f"{greeting} {customer_name}, {merchant_name} here. Your follow-up is due, and I found two slots: "
            f"{labels[0]} or {labels[1]}. Reply 1 for {labels[0]}, 2 for {labels[1]}, or STOP."
        )
        return self._send_route(
            body,
            "multi_choice_slot",
            "merchant_on_behalf",
            "Uses customer recall context and exact available slots with a low-friction slot CTA.",
        )

    def _parse_action(self, raw_response: str) -> dict:
        text = (
            (raw_response or "")
            .replace("```json", "")
            .replace("```JSON", "")
            .replace("```", "")
            .strip()
        )
        if not text:
            raise ValueError("empty LLM response")

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", text)
            if not match:
                raise ValueError("LLM response did not contain a JSON object") from None
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                raise ValueError("LLM response JSON block was malformed") from exc

        if not isinstance(data, dict):
            raise ValueError("LLM response JSON was not an object")
        missing = self.REQUIRED_KEYS - set(data)
        if missing:
            raise ValueError(f"LLM response missing required keys: {sorted(missing)}")
        if data.get("action") != "send":
            raise ValueError('LLM response action must be "send"')
        for key in ("body", "cta", "rationale"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ValueError(f"LLM response {key} must be a non-empty string")

        return {
            "action": "send",
            "body": validator.clamp_body(data["body"].strip()),
            "cta": data["cta"].strip(),
            "rationale": data["rationale"].strip(),
        }

    def _contextual_fallback_action(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        now: datetime | None = None,
    ) -> dict:
        """Category-specific, trigger-specific deterministic fallback when LLM is unavailable."""
        det = self._deterministic_action(category or {}, merchant or {}, trigger or {}, customer, now=now)
        if det:
            return det

        merchant_identity = merchant.get("identity", {}) if merchant else {}
        owner = self._owner_name(merchant or {})
        business = self._merchant_name(merchant or {})
        category_slug = (category or {}).get("slug") or (merchant or {}).get("category_slug") or ""
        trigger_kind = (trigger or {}).get("kind", "context_update")
        trigger_payload = (trigger or {}).get("payload", {}) or {}
        performance = (merchant or {}).get("performance", {}) or {}
        digest_item = self._find_digest_item(category or {}, trigger_payload)
        fact = self._best_fact(trigger_payload, performance, digest_item, merchant or {}, customer)
        locality = merchant_identity.get("locality")
        active_offer = self._select_offer(merchant or {}, trigger or {}, now=now)

        if customer:
            customer_name = self._customer_name(customer)
            greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
            cust_hook = self._customer_category_hook(category_slug, customer)
            offer_part = f" ({active_offer})" if active_offer else ""
            body = (
                f"{greeting} {customer_name}, {business} here regarding {cust_hook} "
                f"({fact}){offer_part}. Want me to hold a convenient slot for you?"
            )
            return self._send_route(
                body,
                "natural_question",
                "merchant_on_behalf",
                "Uses customer, category, and trigger context for a grounded deterministic fallback.",
            )

        salutation = f"Dr. {owner}" if category_slug == "dentists" and not str(owner).startswith("Dr.") else str(owner)
        local_piece = f" in {locality}" if locality else ""
        # Include merchant metrics only when fact didn't already summarize performance
        has_perf_fact = any(tok in fact.lower() for tok in ("views", "calls", "ctr"))
        merchant_stat = "" if has_perf_fact else self._category_perf_summary(category_slug, performance)
        stat_piece = f"; {merchant_stat}" if merchant_stat and "profile is active" not in merchant_stat else ""
        offer_piece = f" with {active_offer}" if active_offer else ""
        next_step = self._category_vocab_hook(category_slug)
        trigger_label = trigger_kind.replace("_", " ")
        body = (
            f"{salutation}, {business}{local_piece} update ({trigger_label}): {fact}{stat_piece}. "
            f"Want me to draft a {next_step} message{offer_piece}?"
        )
        return self._send_route(
            body,
            "natural_question",
            "vera",
            "Uses category voice, merchant metrics, and trigger facts for a grounded deterministic fallback.",
        )

    def _find_digest_item(self, category: dict, trigger_payload: dict) -> dict | None:
        target_ids = {
            trigger_payload.get("top_item_id"),
            trigger_payload.get("digest_item_id"),
            trigger_payload.get("alert_id"),
        }
        target_ids.discard(None)
        for item in category.get("digest", []) or []:
            if item.get("id") in target_ids:
                return item
        return None

    def _merchant_stat(self, performance: dict) -> str:
        if not performance:
            return "your profile metrics are ready"
        parts = []
        for label, key in (("views", "views"), ("calls", "calls"), ("directions", "directions")):
            if performance.get(key) is not None:
                parts.append(f"{performance[key]} {label}")
        if performance.get("ctr") is not None:
            parts.append(f"{self._format_pct(performance['ctr'])} CTR")
        if parts:
            return "30d: " + ", ".join(parts[:4])
        return "your profile metrics are ready"

    def _category_perf_summary(self, category_slug: str, performance: dict) -> str:
        if not performance:
            return f"your {self._category_vocab_hook(category_slug)} profile is active"
        parts = []
        if performance.get("views") is not None:
            parts.append(f"{performance['views']} profile views")
        if performance.get("calls") is not None:
            parts.append(f"{performance['calls']} calls")
        if performance.get("directions") is not None and len(parts) < 2:
            parts.append(f"{performance['directions']} directions")
        if performance.get("ctr") is not None:
            parts.append(f"{self._format_pct(performance['ctr'])} CTR")
        return ", ".join(parts[:3]) if parts else f"your {self._category_vocab_hook(category_slug)} profile is active"

    def _active_offers(self, merchant: dict, now: datetime | None = None) -> list[dict]:
        """Return only non-expired active offers."""
        now_date = (now or datetime.now(timezone.utc)).date()
        valid: list[dict] = []
        for offer in (merchant or {}).get("offers", []) or []:
            if not isinstance(offer, dict) or offer.get("status") != "active" or not offer.get("title"):
                continue
            started = offer.get("started")
            if started:
                try:
                    start_dt = datetime.fromisoformat(str(started).replace("Z", "+00:00")).date()
                    if start_dt > now_date:
                        continue
                except ValueError:
                    pass
            ended = offer.get("ended") or offer.get("expires_at")
            if ended:
                try:
                    end_dt = datetime.fromisoformat(str(ended).replace("Z", "+00:00")).date()
                    if end_dt < now_date:
                        continue
                except ValueError:
                    pass
            valid.append(offer)
        return valid

    def _select_offer(
        self,
        merchant: dict,
        trigger: dict | None = None,
        now: datetime | None = None,
        customer: dict | None = None,
    ) -> str | None:
        """Select the most context-relevant active offer rather than blindly returning the first."""
        valid = self._active_offers(merchant, now=now)
        if not valid:
            return None
        kind = str((trigger or {}).get("kind") or "").lower()
        payload_txt = json.dumps((trigger or {}).get("payload") or {}, default=str).lower()
        customer_txt = json.dumps(customer or {}, default=str).lower()
        if "senior" in customer_txt:
            for o in valid:
                if "senior" in str(o.get("title", "")).lower():
                    return str(o["title"])
        keyword_map = {
            "wedding_package_followup": ("bridal", "wedding", "glow", "facial"),
            "ipl_match_today": ("bogo", "pizza", "combo", "match", "delivery"),
            "corporate_thali_planning": ("thali", "lunch", "combo", "bulk"),
            "recall_due": ("cleaning", "checkup", "consult", "trial", "spa"),
            "trial_followup": ("first month", "trial", "membership"),
            "festival_upcoming": ("bridal", "spa", "hair", "festive", "combo", "thali", "keratin"),
            "seasonal_perf_dip": ("trial", "first month", "body", "combo", "bootcamp"),
            "unplanned_slot_open": ("balayage", "hair", "facial", "cleaning", "consult", "trial"),
        }
        prefs = keyword_map.get(kind, ())
        for kw in prefs:
            for o in valid:
                if kw in str(o.get("title", "")).lower():
                    return str(o["title"])
        for o in valid:
            title_words = [w for w in str(o.get("title", "")).lower().split() if len(w) > 3]
            if any(w in payload_txt for w in title_words):
                return str(o["title"])
        return str(valid[0]["title"])

    def _first_active_offer(self, merchant: dict, now: datetime | None = None) -> str | None:
        return self._select_offer(merchant, now=now)

    def _best_fact(
        self,
        trigger_payload: dict,
        performance: dict,
        digest_item: dict | None,
        merchant: dict,
        customer: dict | None,
    ) -> str:
        if digest_item:
            source = digest_item.get("source")
            trial_n = digest_item.get("trial_n")
            title = digest_item.get("title")
            if trial_n and source and title:
                return f"{title} ({trial_n:,} cases, {source})"
            if source and title:
                return f"{title} ({source})"
            if title:
                return str(title)

        for key in (
            "delta_pct",
            "days_remaining",
            "renewal_amount",
            "days_since_expiry",
            "due_date",
            "deadline_iso",
            "match_time_iso",
            "distance_km",
            "estimated_uplift_pct",
        ):
            if key in trigger_payload and trigger_payload[key] is not None:
                val = trigger_payload[key]
                if key.endswith("_pct"):
                    val = self._format_pct(val)
                elif key.endswith("_date") or key.endswith("_iso"):
                    val = self._format_date(val)
                return f"{key.replace('_', ' ')} is {val}"

        if trigger_payload.get("available_slots"):
            labels = self._slot_labels(trigger_payload["available_slots"])
            if labels:
                return f"available slots {', '.join(labels[:2])}"

        if performance:
            return self._merchant_stat(performance)

        active_offer = self._select_offer(merchant)
        if active_offer:
            return f"active offer {active_offer}"

        if customer:
            relationship = customer.get("relationship", {}) or {}
            visits = relationship.get("visits_total")
            last_visit = relationship.get("last_visit")
            if visits is not None and last_visit:
                return f"{visits} visits, last on {self._format_date(last_visit)}"

        return "latest profile update"

    async def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        return await self._call_gemini(system_prompt, user_prompt)

    async def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY for Gemini composer")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "google-genai SDK is not installed. Install with: pip install google-genai"
            ) from exc

        loop = asyncio.get_running_loop()
        cache_key = (api_key, id(loop))
        client = self._clients.get(cache_key)
        if client is None:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
            )
            self._clients[cache_key] = client
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0,
            max_output_tokens=360,
            response_mime_type="application/json",
        )

        async_client = getattr(client, "aio", None)
        if async_client is not None:
            response = await async_client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )
        else:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model=self.model,
                contents=user_prompt,
                config=config,
            )
        extracted = self._extract_text(response)
        if not extracted.strip():
            raise ValueError("Gemini returned an empty response")
        return extracted

    def _extract_text(self, response: Any) -> str:
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text

        candidates = getattr(response, "candidates", None)
        if candidates:
            parts = []
            for candidate in candidates:
                content = getattr(candidate, "content", None)
                for part in getattr(content, "parts", []) or []:
                    part_text = getattr(part, "text", None)
                    if part_text:
                        parts.append(part_text)
            if parts:
                return "".join(parts)

        return ""

    def _default_model(self, provider: str) -> str:
        return "gemini-3.1-flash-lite"

    def _template_action(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        now: datetime | None = None,
    ) -> dict | None:
        kind = trigger.get("kind")
        kind_text = str(kind or "")
        trigger_id_text = str(trigger.get("id") or trigger.get("trigger_id") or "")
        suppression_text = str(trigger.get("suppression_key") or "")
        payload = trigger.get("payload", {}) or {}
        intent_text = str(payload.get("intent") or payload.get("intent_topic") or "")
        metric_topic = str(payload.get("metric_or_topic") or "")

        if customer:
            if kind == "unplanned_slot_open":
                return self._template_unplanned_slot_open(category, merchant, trigger, customer, now=now)
            if kind == "recall_due":
                return self._template_recall_due(category, merchant, trigger, customer, now=now)
            if kind in {"customer_lapsed_soft", "customer_lapsed_hard"}:
                return self._template_customer_lapsed(category, merchant, trigger, customer, now=now)
            if kind == "appointment_tomorrow":
                return self._template_appointment_tomorrow(category, merchant, trigger, customer)
            if kind == "trial_followup":
                return self._template_trial_followup(category, merchant, trigger, customer, now=now)
            if kind == "chronic_refill_due":
                return self._template_chronic_refill(category, merchant, trigger, customer, now=now)
            if kind == "wedding_package_followup":
                return self._template_wedding_followup(merchant, trigger, customer, now=now)
            if payload.get("available_slots"):
                return self._golden_slot_flow(merchant, trigger, customer)
            return None

        if kind == "unplanned_slot_open":
            return self._template_unplanned_slot_open(category, merchant, trigger, None, now=now)
        if kind == "weather_heatwave":
            return self._template_weather_heatwave(category, merchant, trigger, now=now)
        if kind == "local_news_event":
            return self._template_local_news_event(category, merchant, trigger, now=now)
        if kind == "category_trend_movement":
            return self._template_category_trend_movement(category, merchant, trigger, now=now)
        if kind == "scheduled_recurring":
            return self._template_curious_ask(category, merchant, trigger, now=now)

        if kind == "review_theme_emerged" or metric_topic == "review_theme_emerged":
            return self._template_review_theme(category, merchant, trigger, now=now)
        if kind == "research_digest" or metric_topic == "research_digest":
            return self._template_research_digest(category, merchant, trigger, now=now)
        if (
            kind == "corporate_thali_planning"
            or "corp_thali" in trigger_id_text
            or "corp_thali" in suppression_text
            or "thali" in intent_text
            or intent_text == "corporate_bulk_thali_package"
        ):
            return self._template_corporate_thali_planning(merchant, trigger, now=now)
        if kind == "active_planning_intent" and (category or {}).get("slug") == "gyms":
            return self._golden_gym_planning(merchant, trigger, now=now)
        if kind == "gbp_unverified":
            return self._golden_gbp_unverified(merchant, trigger)
        if (
            kind_text.startswith("festival_upcoming")
            or metric_topic == "festival_upcoming"
            or "festival" in trigger_id_text
            or "festival" in suppression_text
        ):
            return self._template_festival_upcoming_generic(category, merchant, trigger, now=now)
        if kind == "competitor_opened":
            return self._template_competitor_opened(category, merchant, trigger, now=now)
        if kind == "curious_ask_due":
            return self._template_curious_ask(category, merchant, trigger, now=now)
        if kind == "dormant_with_vera":
            return self._template_dormant(category, merchant, trigger, now=now)
        if kind == "ipl_match_today":
            return self._template_ipl_match(category, merchant, trigger, now=now)
        if kind == "milestone_reached":
            return self._template_milestone(category, merchant, trigger, now=now)
        if kind in {"perf_dip", "perf_spike"}:
            return self._template_perf_change(category, merchant, trigger, now=now)
        if kind == "regulation_change":
            return self._template_regulation_change(category, merchant, trigger)
        if kind == "supply_alert":
            return self._template_supply_alert(merchant, trigger)
        if kind == "category_seasonal":
            return self._template_category_seasonal(category, merchant, trigger, now=now)
        if kind == "renewal_due":
            return self._template_renewal_due(merchant, trigger)
        if kind == "cde_opportunity":
            return self._template_cde_opportunity(category, merchant, trigger, now=now)
        if kind == "winback_eligible":
            return self._template_winback(merchant, trigger, now=now)
        if kind == "seasonal_perf_dip":
            return self._template_seasonal_perf_dip(merchant, trigger, now=now)
        return None

    def _customer_category_hook(self, category_slug: str, customer: dict) -> str:
        rel = customer.get("relationship", {}) or {}
        if rel.get("favourite_dish"):
            return f"your favourite {rel['favourite_dish']}"
        if rel.get("chronic_conditions"):
            return f"your {', '.join(str(x) for x in rel['chronic_conditions'][:2])} care"
        services = rel.get("services_received") or []
        if services:
            return str(services[-1]).replace("_", " ")
        mapping = {
            "dentists": "your dental checkup & cleaning",
            "restaurants": "your next table or delivery order",
            "salons": "your next salon appointment",
            "gyms": "your next workout session",
            "pharmacies": "your regular Rx refill",
        }
        return mapping.get(category_slug, "your upcoming visit")

    def _template_recall_due(
        self, category: dict, merchant: dict, trigger: dict, customer: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        merchant_name = self._merchant_name(merchant)
        customer_name = self._customer_name(customer)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        relationship = customer.get("relationship", {}) or {}
        services = relationship.get("services_received") or []
        visits = relationship.get("visits_total")
        default_service = {
            "dentists": "dental recall & cleaning",
            "salons": "salon grooming & hair care",
            "gyms": "training check-in",
            "pharmacies": "monthly Rx check-in",
            "restaurants": "table booking",
        }.get(slug, "follow-up visit")
        service_due = str(
            payload.get("service_due")
            or (services[-1] if services else None)
            or default_service
        ).replace("_", " ")
        raw_due = payload.get("due_date") or relationship.get("last_visit")
        due_text = f" is due on {self._format_date(raw_due)}" if raw_due else ""
        visit_text = f" after {visits} visits" if visits and not payload.get("available_slots") else ""
        slots = self._slot_labels(payload.get("available_slots", []))
        offer = self._select_offer(merchant, trigger, now=now)
        offer_piece = f" ({offer} is active)" if offer and not slots else ""
        greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
        if len(slots) >= 2:
            slot_text = (
                f"Apke liye 2 slots ready hain: {slots[0]} ya {slots[1]}."
                if self._prefers_hindi_mix(customer)
                else f"I found two clean slots: {slots[0]} or {slots[1]}."
            )
            cta = f"Reply 1 for {slots[0]}, 2 for {slots[1]}, or STOP."
            cta_type = "multi_choice_slot"
        else:
            slot_text = (
                "I can reserve your next Rx pickup or home delivery."
                if slug == "pharmacies"
                else "I can hold a fresh slot for your next session."
                if slug == "gyms"
                else "I can hold your next appointment slot."
            )
            cta = "Reply YES to reserve, or STOP." if slug == "pharmacies" else "Reply YES to hold a slot, or STOP."
            cta_type = "binary_yes_stop"
        body = f"{greeting} {customer_name}, {merchant_name} here. Your {service_due}{due_text}{visit_text}{offer_piece}. {slot_text} {cta}"
        return self._send_route(body, cta_type, "merchant_on_behalf", "Customer recall template using service history, human date, and category context.")

    def _template_customer_lapsed(
        self, category: dict, merchant: dict, trigger: dict, customer: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        merchant_name = self._merchant_name(merchant)
        customer_name = self._customer_name(customer)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        relationship = customer.get("relationship", {}) or {}
        days = payload.get("days_since_last_visit")
        services = relationship.get("services_received") or []
        focus = str(
            payload.get("previous_focus")
            or (services[-1] if services else None)
            or relationship.get("favourite_dish")
            or (customer.get("preferences", {}) or {}).get("training_focus")
            or self._customer_category_hook(slug, customer)
        ).replace("_", " ")
        months = payload.get("previous_membership_months")
        visits = relationship.get("visits_total")
        last_visit = relationship.get("last_visit")
        offer = self._select_offer(merchant, trigger, now=now)
        greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
        if days is not None:
            timing = f"It's been {days} days since your last visit"
        elif last_visit:
            timing = f"Your last visit was {self._format_date(last_visit)}"
        else:
            timing = "Checking in from our care list"
        history = f" after {months} membership months" if months is not None else ""
        visit_text = f" ({visits} visits)" if visits is not None else ""
        offer_piece = f" with {offer}" if offer else ""
        identity = merchant.get("identity", {}) or {}
        owner_first = identity.get("owner_first_name")
        locality = identity.get("locality")
        sender_intro = f"{owner_first} from {merchant_name}" if owner_first and slug in {"gyms", "salons"} else merchant_name
        loc_bit = f" ({locality})" if locality and slug in {"gyms", "salons"} else ""
        body = (
            f"{greeting} {customer_name}, {sender_intro}{loc_bit} here. {timing}{history}{visit_text}; no pressure, this happens. "
            f"Want me to hold a no-commitment spot for {focus}{offer_piece}?"
        )
        return self._send_route(body, "natural_question", "merchant_on_behalf", "Customer lapse winback template using owner, locality, visit history, and active offer.")

    def _template_appointment_tomorrow(
        self, category: dict, merchant: dict, trigger: dict, customer: dict
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        merchant_name = self._merchant_name(merchant)
        customer_name = self._customer_name(customer)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        slots = self._slot_labels(payload.get("next_session_options") or payload.get("available_slots") or [])
        appointment_time = payload.get("appointment_time") or payload.get("appointment_at") or (slots[0] if slots else "tomorrow")
        if any(c in str(appointment_time) for c in ("T", "+")):
            appointment_time = self._format_date(appointment_time)
        noun = {
            "dentists": "dental appointment",
            "salons": "salon appointment",
            "gyms": "training session",
            "restaurants": "table reservation",
        }.get(slug, "appointment")
        greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
        body = (
            f"{greeting} {customer_name}, {merchant_name} reminder: your {noun} is scheduled for {appointment_time}. "
            "Reply CONFIRM to keep it, or CANCEL to reschedule."
        )
        return self._send_route(body, "binary_confirm_cancel", "merchant_on_behalf", "Category-aware customer appointment reminder with confirm/cancel CTA.")

    def _template_trial_followup(
        self, category: dict, merchant: dict, trigger: dict, customer: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        merchant_name = self._merchant_name(merchant)
        customer_name = self._customer_name(customer)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        rel = customer.get("relationship", {}) or {}
        raw_date = payload.get("trial_date") or rel.get("last_visit")
        trial_date = self._format_date(raw_date) if raw_date else None
        visits = rel.get("visits_total")
        slots = self._slot_labels(payload.get("next_session_options", []))
        offer = self._select_offer(merchant, trigger, now=now)
        greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
        when_text = f" from {trial_date}" if trial_date else ""
        visit_text = f" ({visits} visits)" if visits is not None and not payload.get("trial_date") else ""
        offer_piece = f" with {offer}" if offer else ""
        session_noun = {
            "gyms": "trial session",
            "pharmacies": "Rx & wellness visit",
            "salons": "salon visit",
            "dentists": "dental consult",
            "restaurants": "visit",
        }.get(slug, "first visit")
        if slots:
            cta = f"Reply YES to hold {slots[0]}, or STOP."
            slot_text = f"Next available slot: {slots[0]}."
        elif slug == "pharmacies":
            cta = "Reply YES to schedule a follow-up or delivery, or STOP."
            slot_text = "We can arrange your next refill or wellness check."
        else:
            cta = "Reply YES to hold your next slot, or STOP."
            slot_text = "I can hold your next session slot." if slug == "gyms" else "I can hold your next appointment slot."
        body = f"{greeting} {customer_name}, {merchant_name} here. Following up on your {session_noun}{when_text}{visit_text}{offer_piece}. {slot_text} {cta}"
        return self._send_route(body, "binary_yes_stop", "merchant_on_behalf", "Customer trial follow-up template using formatted date, visits, and category context.")

    def _template_chronic_refill(
        self, category: dict, merchant: dict, trigger: dict, customer: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        merchant_name = self._merchant_name(merchant)
        customer_name = self._customer_name(customer)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        molecules = payload.get("molecule_list") or ([payload["molecule"]] if payload.get("molecule") else [])
        relationship = customer.get("relationship", {}) or {}
        chronic_conditions = relationship.get("chronic_conditions") or []
        visits = relationship.get("visits_total")
        last_visit = self._format_date(relationship.get("last_visit")) if relationship.get("last_visit") else None
        greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
        offer = self._select_offer(merchant, trigger, now=now, customer=customer)

        if slug == "pharmacies" or molecules or chronic_conditions:
            molecule_text = (
                ", ".join(str(m) for m in molecules)
                if molecules
                else f"your {', '.join(str(x) for x in chronic_conditions)} medicines"
                if chronic_conditions
                else "your regular Rx refill"
            )
            raw_runout = payload.get("stock_runs_out_iso") or payload.get("last_refill")
            delivery = " Saved delivery address ready." if payload.get("delivery_address_saved") else ""
            offer_txt = f" ({offer})" if offer else ""
            if raw_runout:
                body = (
                    f"{greeting} {customer_name}, {merchant_name} here. Your {molecule_text} runs out on {self._format_date(raw_runout)}.{delivery}{offer_txt} "
                    "Reply CONFIRM to dispatch, or STOP."
                )
            else:
                visit_bit = f" (last refill {last_visit})" if last_visit else ""
                body = (
                    f"{greeting} {customer_name}, {merchant_name} here. Time for {molecule_text}{visit_bit}.{delivery}{offer_txt} "
                    "Reply CONFIRM to dispatch, or STOP."
                )
            return self._send_route(body, "binary_confirm_stop", "merchant_on_behalf", "Pharmacy chronic-Rx refill reminder with formatted run-out date.")

        # Category-native check-in when chronic_refill_due fires for non-pharmacy merchants (e.g. T08 dentists)
        hook = self._customer_category_hook(slug, customer)
        visit_bit = f" ({visits} visits, last {last_visit})" if visits and last_visit else ""
        offer_bit = f" — {offer} is open" if offer else ""
        body = (
            f"{greeting} {customer_name}, {merchant_name} here. Checking in on {hook}{visit_bit}{offer_bit}. "
            "Reply YES to hold your next slot, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "merchant_on_behalf", "Category-native recurring check-in adapted to merchant category.")

    def _template_research_digest(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        identity = merchant.get("identity", {}) or {}
        locality = identity.get("locality") or identity.get("city") or "your locality"
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        has_requested_id = bool(payload.get("top_item_id") or payload.get("digest_item_id") or payload.get("alert_id"))
        digest_item = self._find_digest_item(category, payload)
        if not digest_item and not has_requested_id:
            digest_item = (category.get("digest") or [None])[0]
        digest_item = digest_item or {}
        title = digest_item.get("title") or f"latest {str(slug).replace('_', ' ')} digest"
        source = digest_item.get("source") or "category digest"
        trial_n = digest_item.get("trial_n")
        actionable = str(digest_item.get("actionable") or digest_item.get("summary") or "").strip()
        if actionable and actionable[-1] not in ".!?":
            actionable += "."
        trial_text = f" ({trial_n:,}-case sample)" if isinstance(trial_n, int) else ""
        stat = self._merchant_context_anchor(merchant, now=now)
        act_text = f" {actionable}" if actionable else ""
        offer = self._select_offer(merchant, trigger, now=now)
        offer_piece = f"; {offer} fits well" if offer and offer not in stat else ""
        cta_noun = "patient refill note" if slug == "pharmacies" else "customer WhatsApp note" if slug in {"dentists", "salons"} else "post draft"
        body = (
            f"{salutation}, {source} for {business} in {locality}: {title}{trial_text}.{act_text} ({stat}{offer_piece}). "
            f"Want the 2-min summary + {cta_noun}?"
        )
        return self._send_route(body, "natural_question", "vera", "Merchant research digest template using matched digest item and verified merchant metrics.")

    def _template_review_theme(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        if payload.get("theme") and not payload.get("placeholder"):
            return self._golden_review_theme(merchant, trigger, now=now)
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your area"
        review = self._top_review_theme(merchant)
        offer = self._select_offer(merchant, trigger, now=now)
        stats = self._category_perf_summary(slug, merchant.get("performance") or {})
        vocab_cta = {
            "dentists": "patient trust & clinic reply",
            "restaurants": "review reply & order note",
            "salons": "salon review reply & booking post",
            "gyms": "member review reply & trial post",
            "pharmacies": "patient review reply & refill post",
        }.get(slug, "review reply & post")
        if review:
            theme = str(review.get("theme", "customer feedback")).replace("_", " ")
            occ = review.get("occurrences_30d")
            quote = review.get("common_quote")
            q_txt = f' ("{quote}")' if quote else ""
            offer_txt = f" Pair with {offer}." if offer else ""
            body = (
                f"{salutation}, {occ} recent {locality} reviews highlight {theme}{q_txt} for {business} ({stats}).{offer_txt} "
                f"Want a tailored {vocab_cta}?"
            )
            return self._send_route(body, "natural_question", "vera", "Review theme outreach grounded in merchant review themes and metrics.")
        offer_txt = f"; {offer} is live" if offer else ""
        body = (
            f"{salutation}, fresh review patterns emerged for {business} in {locality} ({stats}{offer_txt}). "
            f"Want a {vocab_cta} draft?"
        )
        return self._send_route(body, "natural_question", "vera", "Category-grounded review theme outreach using verified merchant metrics.")

    def _template_festival_upcoming_generic(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        identity = merchant.get("identity", {}) or {}
        locality = identity.get("locality") or identity.get("city") or "your locality"
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        festival = (
            payload.get("festival_name")
            or payload.get("festival")
            or payload.get("name")
        )
        days_until = payload.get("days_until")
        fest_date = self._format_date(payload.get("date")) if payload.get("date") else None
        timing_bits = [f"{days_until} days out" if days_until is not None else "", fest_date or ""]
        timing_str = f" ({', '.join(b for b in timing_bits if b)})" if any(timing_bits) else ""
        seasonal_beats = (category or {}).get("seasonal_beats") or []
        season_hint = seasonal_beats[0].get("note") if seasonal_beats else None
        festival_text = f"{festival}{timing_str}" if festival else "the upcoming festive season"
        active_offer = self._select_offer(merchant, trigger, now=now)
        offer_text = f" featuring {active_offer}" if active_offer else ""
        stat = self._peer_benchmark_note(category, merchant) or self._merchant_context_anchor(merchant, now=now)
        vocab = self._category_vocab_hook(slug)
        season_piece = f" ({season_hint})" if not festival and season_hint else ""
        hi_greeting = "Namaste " if self._prefers_merchant_hindi_mix(merchant) else ""
        cta_tail = "Festive slots bharne ka WhatsApp draft ready karun?" if self._prefers_merchant_hindi_mix(merchant) else "Want me to draft the festive post + WhatsApp?"
        body = (
            f"{hi_greeting}{salutation}, {festival_text} is a high-intent {vocab} window for {business} in {locality}{season_piece} "
            f"({stat}{offer_text}). {cta_tail}"
        )
        return self._send_route(
            body,
            "natural_question",
            "vera",
            "Category-tailored seasonal festival template using merchant stats, language pref, and verified offers.",
        )

    def _template_corporate_thali_planning(
        self, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        identity = merchant.get("identity", {}) or {}
        locality = identity.get("locality") or identity.get("city") or "your locality"
        last_message = payload.get("merchant_last_message")
        offer = self._select_offer(merchant, trigger, now=now)
        offer_txt = f" Pair it with {offer} to boost lunch covers." if offer else ""
        last_message_text = f" You noted '{last_message}', so copy is ready." if last_message else ""
        body = (
            f"{owner}, corporate thali demand is rising near {locality} for {business}.{offer_txt}{last_message_text} "
            "Want me to draft the bulk-order WhatsApp + banner copy?"
        )
        return self._send_route(
            body,
            "open_ended",
            "vera",
            "Restaurant corporate thali planning template using locality, bulk-order intent, and active offer.",
        )

    def _template_wedding_followup(
        self, merchant: dict, trigger: dict, customer: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        merchant_name = self._merchant_name(merchant)
        customer_name = self._customer_name(customer)
        raw_wedding = payload.get("wedding_date") or (customer.get("preferences", {}) or {}).get("wedding_date")
        wedding_date = self._format_date(raw_wedding) if raw_wedding else "your wedding"
        days = payload.get("days_to_wedding")
        window = str(payload.get("next_step_window_open") or "bridal prep window").replace("_", " ")
        trial = self._format_date(payload.get("trial_completed")) if payload.get("trial_completed") else None
        offer = self._select_offer(merchant, trigger, now=now)
        greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
        days_text = f"{days} days to your wedding ({wedding_date})" if days is not None else f"Ahead of {wedding_date}"
        trial_text = f" after your {trial} trial" if trial else ""
        offer_text = f" ({offer})" if offer else ""
        body = (
            f"{greeting} {customer_name}, {merchant_name} here. {days_text}{trial_text}; ideal window for {window}{offer_text}. "
            "Reply YES to hold your bridal-prep slot, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "merchant_on_behalf", "Customer bridal follow-up template using formatted wedding date and prep window.")

    def _template_competitor_opened(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your locality"
        competitor = payload.get("competitor_name")
        distance = payload.get("distance_km")
        their_offer = payload.get("their_offer")
        opened = self._format_date(payload.get("opened_date")) if payload.get("opened_date") else None
        active_offer = self._select_offer(merchant, trigger, now=now)
        review = self._top_review_theme(merchant, positive=True)
        anchor = self._merchant_context_anchor(merchant, now=now)

        peer_note = self._peer_benchmark_note(category, merchant)
        if competitor:
            distance_text = f"{distance}km away" if distance is not None else f"near {locality}"
            opened_text = f" on {opened}" if opened else ""
            offer_part = f" with {their_offer}" if their_offer else ""
            own_offer = f" using {active_offer}" if active_offer else ""
            edge_bits = []
            if peer_note:
                edge_bits.append(peer_note)
            if review:
                edge_bits.append(f"{review.get('occurrences_30d')} reviews praise {str(review.get('theme')).replace('_', ' ')}")
            if edge_bits:
                body = (
                    f"{salutation}, {competitor} opened {distance_text}{opened_text}{offer_part}. "
                    f"For {business} in {locality}, you hold an edge ({'; '.join(edge_bits)}). Want a counter-positioning draft{own_offer}?"
                )
            else:
                body = (
                    f"{salutation}, {competitor} opened {distance_text}{opened_text}{offer_part}. "
                    f"For {business} in {locality}, defend your regulars{own_offer}. Want a counter-positioning draft?"
                )
            return self._send_route(body, "natural_question", "vera", "Merchant competitor template leveraging peer benchmark, review proof, and verified offer.")

        proof_bits = []
        if review:
            proof_bits.append(f"{review.get('occurrences_30d')} positive {str(review.get('theme')).replace('_', ' ')} reviews")
        if active_offer:
            proof_bits.append(f"active {active_offer}")
        stats = peer_note or self._category_perf_summary(slug, merchant.get("performance") or {})
        proof_text = ", ".join(proof_bits) if proof_bits else stats
        vocab = self._category_vocab_hook(slug)
        body = (
            f"{salutation}, nearby competition in {locality} makes {vocab} key for {business}: "
            f"highlight {proof_text} ({stats}). Want a quick positioning draft?"
        )
        return self._send_route(body, "natural_question", "vera", "Category-grounded competitor defense using verified merchant proof and active offer.")

    def _template_curious_ask(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your locality"
        peer_note = self._peer_benchmark_note(category, merchant)
        stats = peer_note or self._category_perf_summary(slug, merchant.get("performance") or {})
        recent_topic = self._recent_merchant_topic(merchant)
        offers = [o["title"] for o in self._active_offers(merchant, now=now)]
        offer_text = f" Live: {offers[0]}." if offers else ""
        ask_noun = {
            "dentists": "treatment or recall topic",
            "restaurants": "dish or combo",
            "salons": "service or bridal package",
            "gyms": "class or membership",
            "pharmacies": "Rx or OTC category",
        }.get(slug, "service")
        ask_tpl = str(payload.get("ask_template") or "").strip()
        focus = payload.get("gap_signal") or payload.get("focus_area") or payload.get("signal") or (
            ask_tpl if ask_tpl and "?" not in ask_tpl and " " not in ask_tpl else None
        )
        if ask_tpl and ("?" in ask_tpl or " " in ask_tpl):
            question = ask_tpl
        elif recent_topic and focus:
            question = f"Since \"{recent_topic}\", want to spotlight {str(focus).replace('_', ' ')}?"
        elif focus:
            question = f"Seeing {str(focus).replace('_', ' ')} — which {ask_noun} should we push?"
        elif recent_topic:
            question = f"Following up on \"{recent_topic}\" — which {ask_noun} is pulling demand now?"
        else:
            question = f"Which {ask_noun} is pulling demand this week?"
        body = (
            f"{salutation}, quick check for {business} in {locality} ({stats}).{offer_text} "
            f"{question} Reply in 1 line and I will draft the Google profile + WhatsApp post."
        )
        return self._send_route(body, "open_ended", "vera", "Category-specific curious-ask grounded in peer stats, history, and trigger focus.")

    def _template_dormant(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your area"
        days = payload.get("days_since_last_merchant_message")
        last_topic = str(payload.get("last_topic") or "").replace("_", " ")
        subscription = merchant.get("subscription", {}) or {}
        performance = merchant.get("performance", {}) or {}
        delta_7d = performance.get("delta_7d") or {}
        anchor = self._merchant_context_anchor(merchant, now=now)

        if slug == "salons" and (last_topic == "subscription expiry" or subscription.get("days_since_expiry")):
            expired_days = subscription.get("days_since_expiry") or days
            lapsed = (merchant.get("customer_aggregate") or {}).get("lapsed_90d_plus")
            offer = self._select_offer(merchant, trigger, now=now) or "a comeback salon slot"
            lapsed_txt = f", {lapsed} clients are 90d+ lapsed" if lapsed is not None else ""
            body = (
                f"{owner}, {business} has been quiet {expired_days} days post-expiry; {locality} shows {anchor}{lapsed_txt}. "
                f"Salon move: soft {offer} client comeback + Google refresh. Want both drafts?"
            )
            return self._send_route(body, "natural_question", "vera", "Salon dormancy template tying expiry and demand to a ready comeback draft.")

        delta_note = ""
        if delta_7d.get("calls_pct") is not None:
            delta_note = f" (7d calls {self._format_pct(delta_7d['calls_pct'])})"
        elif delta_7d.get("views_pct") is not None:
            delta_note = f" (7d views {self._format_pct(delta_7d['views_pct'])})"
        days_text = f"It's been {days} days since we synced" if days is not None else f"Fresh {self._category_vocab_hook(slug)} check-in"
        topic_text = f" on {last_topic}" if last_topic and last_topic != "growth" else ""
        offer = self._select_offer(merchant, trigger, now=now)
        offer_bit = f" around {offer}" if offer else ""
        body = (
            f"{salutation}, {days_text}{topic_text} for {business} in {locality}{delta_note}: {anchor}. "
            f"I can share a quick {self._category_vocab_hook(slug)} draft{offer_bit}. Reply YES to view, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Category-grounded dormancy check-in using 7d deltas and merchant metrics.")

    def _template_ipl_match(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        match = payload.get("match") or "tonight's match"
        venue = payload.get("venue") or "the local stadium"
        city = payload.get("city") or (merchant.get("identity", {}) or {}).get("city", "your city")
        match_time = payload.get("match_time_iso") or "tonight"
        performance = merchant.get("performance", {}) or {}
        offer = self._select_offer(merchant, trigger, now=now)
        display_time = "7:30pm" if "19:30" in str(match_time) else self._format_date(match_time)
        stats = self._category_perf_summary("restaurants", performance)
        if offer:
            offer_line = f" Push {offer} as a match-night delivery special rather than dine-in."
        else:
            offer_line = " Push a delivery-first match combo rather than waiting on dine-in covers."
        body = (
            f"{owner}, {match} at {venue}, {city} starts {display_time}; match hours shift orders to delivery.{offer_line} "
            f"{business} ({stats}). Reply YES for WhatsApp + banner copy, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Restaurant match-night template using verified offers and delivery focus.")

    def _template_milestone(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your area"
        metric = str(payload.get("metric") or "").replace("_", " ")
        value = payload.get("value_now")
        milestone = payload.get("milestone_value")
        ytd = (merchant.get("customer_aggregate") or {}).get("total_unique_ytd")
        stats = self._category_perf_summary(slug, merchant.get("performance") or {})
        customer_noun = {
            "dentists": "patients",
            "restaurants": "diners",
            "salons": "clients",
            "gyms": "members",
            "pharmacies": "customers",
        }.get(slug, "customers")

        if value is not None:
            metric_label = "reviews" if "review" in metric else (metric or "milestone")
            close_txt = f" — just {milestone - value} away from {milestone}" if isinstance(milestone, (int, float)) and isinstance(value, (int, float)) and milestone > value else ""
            body = (
                f"{salutation}, {business} in {locality} reached {value} {metric_label}{close_txt}. "
                f"Great moment to thank {customer_noun} and nudge referrals. Reply YES to draft a thank-you post, or STOP."
            )
            return self._send_route(body, "binary_yes_stop", "vera", "Merchant milestone template using exact count and target milestone.")

        ytd_txt = f"{ytd} {customer_noun} YTD and " if ytd is not None else ""
        offer = self._select_offer(merchant, trigger, now=now)
        offer_bit = f" (pair with {offer})" if offer else ""
        thank_noun = customer_noun.rstrip("s") if customer_noun.endswith("s") else customer_noun
        body = (
            f"{salutation}, {business} in {locality} now reaches {ytd_txt}{stats}. "
            f"Ideal moment for a {thank_noun} thank-you post{offer_bit}. Reply YES to draft it, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Category-aware milestone template grounded in YTD customer count and profile metrics.")

    def _template_perf_change(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your locality"
        aggregate = merchant.get("customer_aggregate", {}) or {}
        performance = merchant.get("performance", {}) or {}
        delta_7d = performance.get("delta_7d") or {}
        kind = trigger.get("kind")
        metric = str(payload.get("metric") or self._best_performance_metric_name(merchant)).replace("_", " ")
        delta = self._format_pct(payload.get("delta_pct")) if payload.get("delta_pct") is not None else None
        if not delta:
            for dk, label in (("calls_pct", "calls"), ("views_pct", "views"), ("ctr_pct", "CTR")):
                if delta_7d.get(dk) is not None:
                    delta = f"{self._format_pct(delta_7d[dk])} on {label}"
                    break
        window = payload.get("window") or "7d"
        baseline = payload.get("vs_baseline")
        driver = payload.get("likely_driver")
        stats = self._category_perf_summary(slug, performance)
        peer_note = self._peer_benchmark_note(category, merchant)
        recent_topic = self._recent_merchant_topic(merchant)
        offers = [o["title"] for o in self._active_offers(merchant, now=now)]

        if slug == "dentists" and kind == "perf_dip":
            lapsed = aggregate.get("lapsed_180d_plus")
            lapsed_txt = f", {lapsed} patients lapsed 180d+" if lapsed is not None else ""
            delta_txt = f"down {delta} over {window}" if delta else f"dipping over {window}"
            base_txt = f" vs baseline {baseline}" if baseline is not None else ""
            bench_txt = f" ({peer_note})" if peer_note else f" ({stats})"
            offer_txt = f" with {offers[0]}" if offers else ""
            topic_txt = f" Note: {recent_topic}." if recent_topic else ""
            body = (
                f"{salutation}, {business} calls are {delta_txt}{base_txt}{bench_txt}{lapsed_txt}.{topic_txt} "
                f"Best clinical move: recall nudge{offer_txt} + Google call-button check. Want both drafts?"
            )
            return self._send_route(body, "natural_question", "vera", "Dentist performance-dip template using peer benchmark, history, lapsed patients, and active offer.")

        if slug == "gyms" and kind == "perf_spike":
            offer_text = ", ".join(offers[:2]) if offers else "a trial session"
            driver_clean = str(driver).replace("_", " ") if driver else "recent class demand"
            delta_txt = f"up {delta} over {window}" if delta else f"trending up over {window}"
            base_txt = f" vs baseline {baseline}" if baseline is not None else ""
            body = (
                f"{owner}, {business} calls are {delta_txt}{base_txt} (driver: {driver_clean}). "
                f"Coach move: lead with {offer_text} to convert warm inquiries ({stats}). Reply YES for the 48h follow-up, or STOP."
            )
            return self._send_route(body, "binary_yes_stop", "vera", "Gym performance-spike template connecting verified driver and active offers.")

        # Category-specific action hooks for all 5 categories (covers placeholder perf_dip / perf_spike too)
        category_action = {
            "dentists": ("patient recall + Google clinic-hours update", "to recover appointment calls"),
            "restaurants": ("menu highlight post + order CTA", "to convert local diner traffic"),
            "salons": ("stylist slot highlight + booking CTA", "to turn salon views into appointments"),
            "gyms": ("trial class push + coach check-in", "to convert studio inquiries into members"),
            "pharmacies": ("chronic-Rx refill + home delivery highlight", "to turn store interest into repeat orders"),
        }.get(slug, ("targeted Google post + offer check", "to capture local demand"))

        signals = merchant.get("signals") or []
        signal_hint = ""
        if "unverified_gbp" in signals:
            signal_hint = " (Google unverified)"
        elif "delivery_not_set_up" in signals:
            signal_hint = " (delivery not set up)"
        offer_hint = f"; active: {offers[0]}" if offers else ""
        trend_txt = f"{delta} over {window}" if delta else f"shifting in {window}"
        action_verb = "protect bookings/calls" if kind == "perf_dip" else "convert rising demand"
        body = (
            f"{salutation}, {business} in {locality} is {trend_txt} ({stats}{signal_hint}{offer_hint}). "
            f"Recommended move to {action_verb}: {category_action[0]} {category_action[1]}. Reply YES to draft it, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Category-specific performance change template grounded in 7d deltas and signals.")

    def _template_regulation_change(self, category: dict, merchant: dict, trigger: dict) -> dict:
        payload = trigger.get("payload", {}) or {}
        digest_item = self._find_digest_item(category, payload) or {}
        owner = self._owner_name(merchant)
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        item_id = payload.get("top_item_id") or payload.get("digest_item_id") or "regulation update"
        deadline = self._format_date(payload.get("deadline_iso")) if payload.get("deadline_iso") else None
        title = digest_item.get("title") or str(item_id).replace("_", " ")
        source = digest_item.get("source")
        source_text = f" ({source})" if source else ""
        deadline_text = f" — deadline {deadline}" if deadline else ""
        body = (
            f"{salutation}, compliance alert: {title}{source_text}{deadline_text}. "
            "I can draft an internal clinic checklist and patient notice. Reply YES to draft it, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Merchant regulation template using digest source and formatted deadline.")

    def _template_supply_alert(self, merchant: dict, trigger: dict) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your area"
        molecule = payload.get("molecule") or "medicine"
        batches = payload.get("affected_batches") or []
        batch_text = ", ".join(str(batch) for batch in batches) if batches else "affected batches"
        manufacturer = payload.get("manufacturer") or "manufacturer"
        affected_count = payload.get("affected_chronic_count") or payload.get("affected_patients")
        count_txt = f" ({affected_count} chronic-Rx patients affected)" if affected_count is not None else ""
        body = (
            f"{owner}, urgent at {business}, {locality}: {manufacturer} flagged {molecule} batches {batch_text}{count_txt}. "
            "Want me to draft their WhatsApp notice + replacement-pickup workflow?"
        )
        return self._send_route(body, "natural_question", "vera", "Pharmacy supply-alert template using molecule, batches, and affected patient count.")

    def _template_weather_heatwave(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or (merchant.get("identity", {}) or {}).get("city") or "your area"
        temp = payload.get("temperature_c") or payload.get("temp_c") or payload.get("peak_temp_c")
        temp_txt = f"{temp}°C heatwave" if temp is not None else "peak heatwave"
        offer = self._select_offer(merchant, trigger, now=now)
        action_by_cat = {
            "restaurants": "afternoon dine-in drops as diners order in — push chilled/delivery combos",
            "pharmacies": "heat boosts ORS & sunscreen demand — highlight cool-hour delivery",
            "salons": "daytime walk-ins slow — push evening slots & cooling care",
            "gyms": "midday energy dips — nudge morning/evening indoor batches",
            "dentists": "peak afternoon heat delays walk-ins — offer early/evening slots",
        }.get(slug, "afternoon footfall shifts toward home delivery & cooler hours")
        offer_txt = f" featuring {offer}" if offer else ""
        body = (
            f"{salutation}, with a {temp_txt} in {locality}, {action_by_cat} at {business}{offer_txt}. "
            "Want me to draft the WhatsApp + Google update?"
        )
        return self._send_route(body, "natural_question", "vera", "Weather heatwave trigger adapted to category demand shift and active offer.")

    def _template_local_news_event(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your area"
        event = payload.get("event_name") or payload.get("event") or payload.get("headline") or payload.get("topic") or "local event"
        footfall = payload.get("expected_footfall") or payload.get("crowd_estimate")
        date_val = payload.get("date") or payload.get("event_date")
        when = self._format_date(date_val) if date_val else ""
        event_bits = [str(event)]
        if when:
            event_bits.append(when)
        if footfall is not None:
            event_bits.append(f"~{footfall} attendees")
        offer = self._select_offer(merchant, trigger, now=now)
        offer_txt = f" around {offer}" if offer else ""
        hook = self._category_vocab_hook(slug)
        lead = f"{salutation}, " if salutation.lower() != business.lower() else ""
        biz_end = f" past {business}" if salutation.lower() != business.lower() else f" near {business}"
        body = (
            f"{lead}{' — '.join(event_bits)} near {locality} brings extra local movement{biz_end}. "
            f"Want a quick {hook} post{offer_txt} ready to capture that crowd?"
        )
        return self._send_route(body, "natural_question", "vera", "Local news/event trigger tied to locality traffic and active offer.")

    def _template_category_trend_movement(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your area"
        trend_signals = (category or {}).get("trend_signals") or []
        top_sig = trend_signals[0] if trend_signals else {}
        query = payload.get("query") or payload.get("trend") or payload.get("topic") or top_sig.get("query")
        delta = payload.get("delta_yoy") if payload.get("delta_yoy") is not None else payload.get("delta_pct") or top_sig.get("delta_yoy")
        delta_txt = f" (+{self._format_pct(abs(delta))})" if delta is not None else ""
        trend_phrase = f'"{query}"{delta_txt}' if query else f"local {slug} demand shift"
        offer = self._select_offer(merchant, trigger, now=now)
        agg = merchant.get("customer_aggregate", {}) or {}
        proof = f" With {agg['chronic_rx_count']} chronic-Rx customers, want" if slug == "pharmacies" and agg.get("chronic_rx_count") is not None else " Want"
        offer_txt = f"featuring {offer}" if offer else "with a crisp local offer post"
        body = (
            f"{salutation}, searches for {trend_phrase} are climbing near {business}, {locality}.{proof} me to draft a Google + WhatsApp update {offer_txt} to capture it?"
        )
        return self._send_route(body, "natural_question", "vera", "Category trend movement trigger using search query growth, locality, and active offer.")

    def _template_unplanned_slot_open(
        self, category: dict, merchant: dict, trigger: dict, customer: dict | None, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        slug = (category or {}).get("slug") or merchant.get("category_slug") or ""
        business = self._merchant_name(merchant)
        slots = self._slot_labels(payload.get("available_slots") or [])
        single_slot = payload.get("slot_time") or payload.get("slot_label") or (slots[0] if slots else None)
        stylist = payload.get("stylist") or payload.get("provider") or payload.get("doctor")
        stylist_txt = f" with {stylist}" if stylist else ""
        offer = self._select_offer(merchant, trigger, now=now)

        if customer:
            cust_name = self._customer_name(customer)
            greeting = "Namaste" if self._prefers_hindi_mix(customer) else "Hi"
            services = (customer.get("relationship") or {}).get("services_received") or []
            matched_service = None
            if offer and services:
                offer_l = offer.lower()
                matched_service = next((s for s in reversed(services) if str(s).lower().replace("_", " ") in offer_l), None)
            service_txt = str(
                payload.get("service")
                or matched_service
                or (services[-1] if services else self._customer_category_hook(slug, customer))
            ).replace("_", " ")
            offer_txt = f" ({offer})" if offer and service_txt.lower() not in offer.lower() else (f": {offer}" if offer else "")
            if len(slots) >= 2:
                cta_line = (
                    f"Apke liye 2 fresh slots khule hain{stylist_txt}: {slots[0]} ya {slots[1]}. Reply 1, 2, ya apna time batayein."
                    if self._prefers_hindi_mix(customer)
                    else f"Two open slots just freed up{stylist_txt}: {slots[0]} or {slots[1]}. Reply 1, 2, or a time that suits you."
                )
                body = f"{greeting} {cust_name}, {business} here — perfect opening for your {service_txt}{offer_txt}. {cta_line}"
                return self._send_route(body, "multi_choice_slot", "merchant_on_behalf", "Unplanned slot opening matched to customer service history and active offer.")
            slot_line = f" on {single_slot}" if single_slot else " today/tomorrow"
            body = (
                f"{greeting} {cust_name}, {business} here — a slot just opened{slot_line}{stylist_txt} for {service_txt}{offer_txt}. "
                "Want me to hold it for you?"
            )
            return self._send_route(body, "natural_question", "merchant_on_behalf", "Unplanned slot opening sent to matched customer.")

        owner = self._owner_name(merchant)
        salutation = owner if slug != "dentists" or str(owner).startswith("Dr.") else f"Dr. {owner}"
        slot_desc = ", ".join(slots[:2]) if slots else (str(single_slot) if single_slot else "a prime slot")
        offer_txt = f" with {offer}" if offer else ""
        body = (
            f"{salutation}, {business} has an open slot ({slot_desc}{stylist_txt}). "
            f"Want me to ping recent/waitlisted customers{offer_txt} to fill it fast?"
        )
        return self._send_route(body, "natural_question", "vera", "Unplanned slot opening alert for merchant to backfill open capacity.")

    def _template_category_seasonal(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your locality"
        aggregate = merchant.get("customer_aggregate", {}) or {}
        performance = merchant.get("performance", {}) or {}
        season = payload.get("season") or "seasonal demand"
        trends = payload.get("trends") or []
        trends_text = ", ".join(str(trend).replace("_", " ") for trend in trends[:4]) if trends else "category demand shift"
        if merchant.get("category_slug") == "pharmacies":
            short_trends = (
                trends_text.replace("ORS demand +40", "ORS +40%")
                .replace("sunscreen demand +38", "sunscreen +38%")
                .replace("antifungal demand +45", "anti-fungal +45%")
                .replace("cold cough demand -60", "cold/cough -60%")
            )
            chronic = aggregate.get("chronic_rx_count")
            rep = self._format_pct(aggregate.get("repeat_customer_pct")) if aggregate.get("repeat_customer_pct") is not None else None
            dirs = performance.get("directions")
            cust_bits = []
            if chronic is not None:
                cust_bits.append(f"{chronic} chronic-Rx customers")
            if rep:
                cust_bits.append(f"{rep} repeats")
            if dirs is not None:
                cust_bits.append(f"{dirs} store directions")
            cust_txt = ", ".join(cust_bits) if cust_bits else self._category_perf_summary("pharmacies", performance)
            body = (
                f"{owner}, summer shelf mix shift at {business}, {locality}: {short_trends}. "
                f"With {cust_txt}, move ORS/SPF/anti-fungal to front counter. Reply YES for shelf list + WhatsApp, or STOP."
            )
            return self._send_route(body, "binary_yes_stop", "vera", "Pharmacy seasonal template using summer demand, chronic-Rx base, and counter action.")
        action = " Shelf/menu priority recommended." if payload.get("shelf_action_recommended") else ""
        body = (
            f"{owner}, {season} trend is active for {business}: {trends_text}.{action} "
            "Reply YES for a seasonal priority list + WhatsApp draft, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Merchant seasonal category template using season and trend list.")

    def _template_renewal_due(self, merchant: dict, trigger: dict) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        category = merchant.get("category_slug") or ""
        performance = merchant.get("performance", {}) or {}
        plan = payload.get("plan") or (merchant.get("subscription", {}) or {}).get("plan") or "Pro"
        days = payload.get("days_remaining")
        amount = payload.get("renewal_amount")
        days_text = f"{days} days remaining" if days is not None else "renewal window is open"
        amount_text = f" (₹{amount})" if amount is not None else ""
        stats = self._category_perf_summary(category, performance)
        if category == "dentists":
            lapsed = (merchant.get("customer_aggregate") or {}).get("lapsed_180d_plus")
            lapsed_txt = f" and {lapsed} patients lapsed 180d+" if lapsed is not None else ""
            body = (
                f"Dr. {owner}, {plan} renewal has {days_text}{amount_text}; {business} shows {stats}{lapsed_txt}. "
                "Renew only if we focus it on patient recall recovery, not vanity posts. Reply YES for the ROI summary, or STOP."
            )
            return self._send_route(body, "binary_yes_stop", "vera", "Dentist subscription-renewal template with ROI focus.")
        body = (
            f"{owner}, {business} {plan} renewal has {days_text}{amount_text} ({stats}). "
            "I can prepare a 2-line renewal ROI summary to review. Reply YES to draft it, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Merchant renewal template using plan, days remaining, and performance.")

    def _template_cde_opportunity(
        self, category: dict, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        digest_item = self._find_digest_item(category, payload) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        performance = merchant.get("performance", {}) or {}
        item_id = payload.get("digest_item_id") or "CDE opportunity"
        title = digest_item.get("title") or str(item_id).replace("_", " ")
        short_title = str(title).split(" — ", 1)[0]
        date = digest_item.get("date")
        credits = payload.get("credits")
        fee = payload.get("fee")
        credits_text = f" ({credits} credits)" if credits is not None else ""
        fee_text = "free for IDA members" if fee == "free_for_members" else str(fee) if fee else "open registration"
        offer = self._select_offer(merchant, trigger, now=now)
        offer_bit = f"; {offer} live" if offer else ""
        date_text = f" on {self._format_date(date)}" if date else ""
        salutation = owner if str(owner).startswith("Dr.") else f"Dr. {owner}"
        stats = self._category_perf_summary("dentists", performance)
        body = (
            f"{salutation}, {short_title}{date_text} is {fee_text}{credits_text}. "
            f"For {business} ({stats}{offer_bit}), pair it with a patient-ed post on digital scans. Reply YES for the draft, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Dentist CDE template tying credits, fee, and clinic metrics to patient education.")

    def _template_winback(
        self, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your locality"
        performance = merchant.get("performance", {}) or {}
        days = payload.get("days_since_expiry")
        dip = self._format_pct(payload.get("perf_dip_pct")) if payload.get("perf_dip_pct") is not None else "post-expiry dip"
        lapsed = payload.get("lapsed_customers_added_since_expiry")
        offer = self._select_offer(merchant, trigger, now=now)
        if merchant.get("category_slug") == "salons":
            offer_txt = offer or "a soft salon comeback"
            lapsed_txt = f", {lapsed} more lapsed clients" if lapsed is not None else ""
            body = (
                f"{owner}, {business} in {locality} is {days} days post-expiry: calls {dip}{lapsed_txt} ({performance.get('calls')} calls/30d). "
                f"Salon move: {offer_txt} to warm clients before renewal. Reply YES for winback copy, or STOP."
            )
            return self._send_route(body, "binary_yes_stop", "vera", "Salon winback template tying expiry and call dip to verified comeback offer.")
        days_text = f"{days} days post-expiry" if days is not None else "post-expiry"
        lapsed_text = f", {lapsed} lapsed customers" if lapsed is not None else ""
        offer_bit = f" using {offer}" if offer else ""
        body = (
            f"{owner}, {business} is {days_text} ({dip}{lapsed_text}). "
            f"I can draft a low-risk winback campaign{offer_bit}. Reply YES to draft it, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Merchant winback template using expiry, dip, and verified offer.")

    def _template_seasonal_perf_dip(
        self, merchant: dict, trigger: dict, now: datetime | None = None
    ) -> dict:
        payload = trigger.get("payload", {}) or {}
        owner = self._owner_name(merchant)
        business = self._merchant_name(merchant)
        locality = (merchant.get("identity", {}) or {}).get("locality") or "your locality"
        performance = merchant.get("performance", {}) or {}
        offer = self._select_offer(merchant, trigger, now=now)
        metric = str(payload.get("metric") or "performance").replace("_", " ")
        delta = self._format_pct(payload.get("delta_pct")) if payload.get("delta_pct") is not None else "changed"
        window = payload.get("window") or "latest window"
        season_note = str(payload.get("season_note") or "seasonal pattern").replace("_", " ")
        if merchant.get("category_slug") == "gyms":
            stats = self._category_perf_summary("gyms", performance)
            offer_text = f" with {offer}" if offer else ""
            body = (
                f"{owner}, {business} in {locality} has {metric} {delta} over {window} ({season_note}; {stats}). "
                f"Coach move: skip cold ads and re-engage warm trial leads{offer_text}. Want the retention challenge + referral draft?"
            )
            return self._send_route(body, "natural_question", "vera", "Gym seasonal-dip template using seasonal context, verified offer, and coach-style action.")
        body = (
            f"{owner}, {metric} is {delta} over {window} for {business} ({season_note}). "
            "I can draft a retention-first outreach plan. Reply YES to draft it, or STOP."
        )
        return self._send_route(body, "binary_yes_stop", "vera", "Merchant seasonal performance dip template using delta, window, and season note.")

    def _deterministic_action(
        self,
        category: dict,
        merchant: dict,
        trigger: dict,
        customer: dict | None,
        now: datetime | None = None,
    ) -> dict | None:
        if not trigger:
            return None
        return self._template_action(category, merchant, trigger, customer, now=now)

    def _send(self, body: str, cta: str, rationale: str) -> dict:
        return {
            "action": "send",
            "body": validator.clamp_body(body),
            "cta": cta,
            "rationale": rationale,
        }

    def _send_route(self, body: str, cta: str, send_as: str, rationale: str) -> dict:
        action = self._send(body, cta, rationale)
        action["send_as"] = send_as
        return action

    def _owner_name(self, merchant: dict) -> str:
        identity = merchant.get("identity", {}) or {}
        return str(identity.get("owner_first_name") or identity.get("name") or "Team")

    def _merchant_name(self, merchant: dict) -> str:
        identity = merchant.get("identity", {}) or {}
        return str(identity.get("name") or "your business")

    def _customer_name(self, customer: dict) -> str:
        identity = customer.get("identity", {}) or {}
        return str(identity.get("name") or "there")

    def _prefers_hindi_mix(self, customer: dict | None) -> bool:
        if not customer:
            return False
        language_pref = str((customer.get("identity", {}) or {}).get("language_pref", "")).lower()
        return "hi" in language_pref or "mix" in language_pref

    def _prefers_merchant_hindi_mix(self, merchant: dict | None) -> bool:
        if not merchant:
            return False
        langs = (merchant.get("identity", {}) or {}).get("languages") or []
        return any(str(lang).lower().startswith("hi") for lang in langs)

    def _peer_benchmark_note(self, category: dict, merchant: dict) -> str | None:
        peer = (category or {}).get("peer_stats") or {}
        perf = (merchant or {}).get("performance") or {}
        m_ctr = perf.get("ctr")
        p_ctr = peer.get("avg_ctr")
        if m_ctr is not None and p_ctr is not None:
            return f"{self._format_pct(m_ctr)} CTR vs {self._format_pct(p_ctr)} peer avg"
        m_calls = perf.get("calls")
        p_calls = peer.get("avg_calls_30d")
        if m_calls is not None and p_calls is not None:
            return f"{m_calls} calls vs {p_calls} peer avg"
        return None

    def _recent_merchant_topic(self, merchant: dict) -> str | None:
        history = (merchant or {}).get("conversation_history") or []
        for item in reversed(history):
            if isinstance(item, dict) and str(item.get("from") or "").lower() == "merchant" and item.get("body"):
                snippet = " ".join(str(item["body"]).split()).strip()
                if len(snippet) > 70:
                    snippet = snippet[:67].rsplit(" ", 1)[0] + "..."
                return snippet
        return None

    def _slot_labels(self, slots: Any) -> list[str]:
        if not isinstance(slots, list):
            return []
        labels: list[str] = []
        for slot in slots:
            if isinstance(slot, dict) and slot.get("label"):
                labels.append(str(slot["label"]))
        return labels

    def _first_percent(self, text: str) -> str | None:
        match = re.search(r"\b\d+(?:\.\d+)?%", text or "")
        return match.group(0) if match else None

    def _format_pct(self, value: Any) -> str:
        if isinstance(value, (int, float)):
            pct = value * 100 if abs(value) <= 1 else value
            return f"{pct:g}%"
        return str(value)

    def _format_date(self, value: Any) -> str:
        if not value:
            return ""
        raw = str(value).strip()
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            month = dt.strftime("%b")
            day = str(dt.day)
            if "T" in raw and (dt.hour != 0 or dt.minute != 0):
                hour_12 = dt.hour % 12 or 12
                ampm = "am" if dt.hour < 12 else "pm"
                mins = f":{dt.minute:02d}" if dt.minute else ""
                return f"{day} {month}, {hour_12}{mins}{ampm}"
            return f"{day} {month}"
        except ValueError:
            return raw

    def _top_review_theme(self, merchant: dict, positive: bool = False) -> dict | None:
        themes = merchant.get("review_themes", []) or []
        if positive:
            themes = [theme for theme in themes if theme.get("sentiment") == "pos"]
        themes = [theme for theme in themes if theme.get("occurrences_30d") is not None]
        if not themes:
            return None
        return max(themes, key=lambda theme: theme.get("occurrences_30d") or 0)

    def _best_performance_metric_name(self, merchant: dict) -> str:
        performance = merchant.get("performance", {}) or {}
        for key, label in (
            ("profile_views_30d", "profile views"),
            ("views_30d", "profile views"),
            ("views", "profile views"),
            ("calls_30d", "calls"),
            ("calls", "calls"),
            ("directions_30d", "directions"),
            ("directions", "directions"),
            ("ctr", "CTR"),
        ):
            if performance.get(key) is not None:
                return label
        return "merchant performance"

    def _merchant_context_anchor(self, merchant: dict, now: datetime | None = None) -> str:
        performance = merchant.get("performance", {}) or {}
        aggregate = merchant.get("customer_aggregate", {}) or {}
        offers = [o["title"] for o in self._active_offers(merchant, now=now)]
        parts: list[str] = []
        for key, label in (
            ("profile_views_30d", "views"),
            ("views_30d", "views"),
            ("views", "views"),
            ("calls_30d", "calls"),
            ("calls", "calls"),
            ("directions_30d", "directions"),
            ("directions", "directions"),
        ):
            value = performance.get(key)
            if value is not None:
                parts.append(f"{value} {label}")
            if len(parts) >= 2:
                break
        ctr = performance.get("ctr")
        if ctr is not None:
            parts.append(f"{self._format_pct(ctr)} CTR")
        if offers and len(parts) < 3:
            parts.append(f"active offer: {offers[0]}")
        for key, label in (
            ("total_active_members", "active members"),
            ("delivery_orders_30d", "delivery orders"),
            ("chronic_rx_count", "chronic-Rx customers"),
            ("lapsed_180d_plus", "lapsed customers"),
            ("high_risk_adult_count", "high-risk adults"),
        ):
            value = aggregate.get(key)
            if value is not None and len(parts) < 4:
                parts.append(f"{value} {label}")
                break
        return ", ".join(parts[:4]) if parts else "the latest merchant profile"
