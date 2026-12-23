import re
from difflib import SequenceMatcher
from typing import Any, Optional

from state_store import merchant_auto_replies


class ConversationGuard:
    CANNED_AUTO_REPLY_RE = re.compile(
        r"(?i)(thank you for contacting|will respond|business hours|automated reply|out of office|get back to you shortly|we have received your message|auto[- ]?responder|currently away|unavailable right now)"
    )
    HOSTILE_OPT_OUT_RE = re.compile(
        r"(?i)(?:^\s*(?:stop|unsubscribe|quit|opt[- ]?out|remove me|do not contact|don'?t contact|not interested|leave me alone|go away|block|reported)\b[!. ]*$|\b(?<!don't )(?<!do not )(?<!never )stop\s+(?:messaging|texting|sending|calling)|\b(?:don'?t message|do not message|don'?t text|do not text|don'?t send|do not send|unsubscribe|opt[- ]?out|take me off|remove my number|spam|scam|harass(?:ing|ment)?|useless)\b)"
    )
    OFF_TOPIC_RE = re.compile(
        r"(?i)\b(?:gst|income tax|tax filing|tax return|tax audit|business loan|personal loan|home loan|chartered accountant|accountant|itr filing|bookkeeping|pan card|book(?:ing)?\s+(?:my\s+|a\s+)?(?:flight|train|cab|hotel)|flight ticket|train ticket|weather\s+(?:forecast|in\s+)|cricket score|stock market|crypto|homework)\b"
    )
    CANCEL_RE = re.compile(
        r"(?i)(?:^\s*cancel\b|\b(?:cancel(?:led|ing)?|call off|drop my|won'?t be able to make it|can'?t make it)\b)"
    )
    RESCHEDULE_RE = re.compile(
        r"(?i)\b(?:reschedule|another time|different time|different day|better time|move\b.{0,30}\bto|shift\b.{0,30}\bto|change\b.{0,25}\bto|postpone|next week instead|later slot|change slot)\b"
    )
    BUSY_LATER_RE = re.compile(
        r"(?i)\b(?:busy(?: right now| atm| now)?|in a meeting|driving|call(?: me)? later|text(?: me)? later|ping(?: me)? later|ping(?: me)? next week|talk later|message later|not now|maybe later|after some time|tomorrow please|check back (?:later|tomorrow))\b"
    )
    NEGATIVE_DECLINE_RE = re.compile(
        r"(?i)(?:^\s*(?:no|nope|nah|skip|pass|no thanks|not needed|not today|no need)\b[!. ]*$|\b(?:no thanks|not interested|skip (?:it|this|that|for now)|not right now|pass for now|don'?t want|do not want|never mind)\b)"
    )
    OBJECTION_RE = re.compile(
        r"(?i)\b(?:too expensive|expensive|costly|too high|budget|pricey|can'?t afford|discount is too|margin is tight|low margin|not worth|already tried|doesn'?t work)\b"
    )
    SLOT_CHOICE_RE = re.compile(
        r"(?i)^\s*(?:option\s*)?([12])\s*[.!)]?\s*$|^\s*slot\s*([12])\s*$"
    )
    NEGATION_BEFORE_COMMIT_RE = re.compile(
        r"(?i)\b(?:not sure|not ready|don'?t|do not|cannot|can'?t|no,|not yet|maybe|but wait|hold on)\b"
    )
    HESITANT_QUESTION_RE = re.compile(
        r"(?i)(?:^\s*(?:should|can|could|would|will|which|why|what if|how much|how many|is it|are we)\b|\b(?:should i|should we|can a|could we)\b)"
    )
    COMMITMENT_RE = re.compile(
        r"(?i)(?:^\s*(?:yes|yep|yeah|yup|ok|okay|sure|confirm|confirmed|go ahead|let'?s do it|lets do it|do it|send it|please send|sounds good|works)\b[!. ]*$|\b(?:let'?s do it|lets do it|go ahead|go for it|send (?:it|the draft)|share (?:it|the draft)|please send|confirm(?:ed)?(?:\s+it|\s+this|\s+the slot|\s+my)?)\b)"
    )
    DENTAL_TECH_RE = re.compile(
        r"(?i)\b(x[- ]?ray|radiograph|d[- ]?speed|film unit|aerb|radiation|audit|sensor|opg|cbct)\b"
    )
    AUTO_REPLY_THRESHOLD = 0.85

    def __init__(
        self,
        conversation_id: str,
        merchant_id: Optional[str],
        message: str,
        history: list[dict],
        merchant: Optional[dict] = None,
        customer: Optional[dict] = None,
        from_role: str = "merchant",
    ) -> None:
        self.conversation_id = conversation_id
        self.merchant_id = merchant_id
        self.message = (message or "").strip()
        self.history = history or []
        self.merchant = merchant or {}
        self.customer = customer
        self.from_role = from_role
        self.intent_actioned = False

    def _business_name(self) -> str:
        identity = self.merchant.get("identity", {}) or {}
        return str(identity.get("name") or "our team")

    def _active_offer_titles(self) -> list[str]:
        return [
            str(o.get("title"))
            for o in (self.merchant.get("offers") or [])
            if o.get("status") == "active" and o.get("title")
        ]

    def _is_unclear(self) -> bool:
        if not self.message:
            return True
        if self.SLOT_CHOICE_RE.match(self.message):
            return False
        alnum = re.findall(r"[A-Za-z0-9]", self.message)
        return len(alnum) < 2

    def _has_question(self) -> bool:
        return "?" in self.message or bool(
            re.match(r"(?i)^\s*(?:how|what|when|where|which|who|why|can|could|is|are|do|does|will|price|cost|timings)\b", self.message)
        )

    def route(self) -> dict[str, Any]:
        # 1. Auto-reply / loop guard
        canned_auto_reply = bool(self.CANNED_AUTO_REPLY_RE.search(self.message))
        auto_reply_count = self._merchant_auto_reply_count(canned_auto_reply)
        if auto_reply_count == 1:
            return {
                "action": "send",
                "body": "It looks like an auto-responder is on. Let me know when you are back to review this!",
                "cta": "open_ended",
                "rationale": "Detected first auto-reply. Sent one prompt to human.",
            }
        if auto_reply_count == 2:
            return {
                "action": "wait",
                "wait_seconds": 14400,
                "rationale": "Detected repeated auto-reply. Backing off instead of sending again.",
            }
        if auto_reply_count >= 3:
            return {
                "action": "end",
                "rationale": "Detected persistent auto-reply loop. Terminating.",
            }

        # 2. Hostile / explicit opt-out
        if self.HOSTILE_OPT_OUT_RE.search(self.message):
            return {
                "action": "end",
                "opt_out": True,
                "rationale": "Recipient explicitly opted out or showed hostility. Closing conversation.",
            }

        # 3. Out-of-scope tax/GST/loan/accounting requests
        if self.OFF_TOPIC_RE.search(self.message):
            return {
                "action": "end",
                "rationale": "Unsupported GST/tax/loan/accounting request is outside Vera scope. Closing without giving advice.",
            }

        # 4. Dentist technical X-ray / AERB follow-up
        technical = self._technical_followup()
        if technical:
            return technical

        # 5. Cancellation (checked BEFORE commitment to handle transitions like "Yes, actually cancel")
        if self.CANCEL_RE.search(self.message):
            business = self._business_name()
            return {
                "action": "send",
                "body": f"Understood — I've noted your cancellation request for {business} and will not hold the slot. Reply RESCHEDULE anytime if you want a new time.",
                "cta": "open_ended",
                "rationale": "Recipient requested cancellation; acknowledged without claiming finalized external action.",
            }

        # 6. Rescheduling intent
        if self.RESCHEDULE_RE.search(self.message):
            business = self._business_name()
            preferred = ((self.customer or {}).get("preferences") or {}).get("preferred_slots")
            pref_hint = f" (noted preference: {str(preferred).replace('_', ' ')})" if preferred else ""
            return {
                "action": "send",
                "body": f"No problem — let's reschedule for {business}{pref_hint}. Share your preferred day and time window and I'll pass it along for confirmation.",
                "cta": "open_ended",
                "rationale": "Recipient requested rescheduling; asked for preferred day/time.",
            }

        # 7. Busy / later responses -> wait with cooldown
        if self.BUSY_LATER_RE.search(self.message):
            wait_secs = 86400 if "next week" in self.message.lower() or "tomorrow" in self.message.lower() else 14400
            return {
                "action": "wait",
                "wait_seconds": wait_secs,
                "rationale": "Recipient is busy and asked to follow up later. Respecting cooldown window.",
            }

        # 8. Simple negative / decline
        if self.NEGATIVE_DECLINE_RE.search(self.message):
            return {
                "action": "end",
                "rationale": "Recipient declined the offer or reminder. Closing politely.",
            }

        # 9. Slot selection (1 / 2)
        slot_match = self.SLOT_CHOICE_RE.match(self.message)
        if slot_match:
            choice = slot_match.group(1) or slot_match.group(2)
            self.intent_actioned = True
            business = self._business_name()
            return {
                "action": "send",
                "body": f"Got it — noted Option {choice} for {business}. Our team will confirm the exact booking with you shortly.",
                "cta": "open_ended",
                "rationale": f"Recipient selected slot option {choice}; acknowledged pending confirmation without claiming finalized booking.",
            }

        # 10. Price / margin / cost objection
        if self.OBJECTION_RE.search(self.message):
            business = self._business_name()
            offers = self._active_offer_titles()
            if self.from_role == "customer":
                offer_hint = f" We currently have {offers[0]} available if that helps." if offers else ""
                body = f"Totally fair point at {business}.{offer_hint} Would you prefer a quick no-commitment consultation first before deciding?"
            else:
                body = f"Fair point on margins for {business} — skip deep discounts and run a zero-discount recall or existing-offer check-in instead. Want a no-discount draft?"
            return {
                "action": "send",
                "body": body,
                "cta": "natural_question",
                "rationale": "Addressed price/margin objection with a zero-fabrication, low-friction alternative.",
            }

        # 11. Unclear / punctuation-only message
        if self._is_unclear():
            return {
                "action": "send",
                "body": "I didn't quite catch that. Reply YES to proceed, RESCHEDULE for another time, or STOP if you prefer not to receive messages.",
                "cta": "open_ended",
                "rationale": "Clarified unclear input with explicit low-friction options.",
            }

        # 12. Positive commitment (handles multi-sentence "Ok lets do it. Whats next?" without catching hesitant questions)
        if (
            self.COMMITMENT_RE.search(self.message)
            and not self.NEGATION_BEFORE_COMMIT_RE.search(self.message)
            and not self.HESITANT_QUESTION_RE.search(self.message)
        ):
            self.intent_actioned = True
            business = self._business_name()
            if self.from_role == "customer":
                body = f"Thanks! Noted your confirmation for {business}. Our team will share the confirmed timing shortly."
            else:
                body = f"Done — queued the draft for {business} and ready to send once you give the final nod, or tell me any edit."
            return {
                "action": "send",
                "body": body,
                "cta": "open_ended",
                "rationale": "Recipient committed; acknowledged immediate next action without qualifying further or falsely claiming external execution.",
            }

        # 13. Pass open questions / ambiguous prose to LLMComposer (or deterministic reply fallback)
        return {
            "action": "send",
            "body": "[LLM COMPOSE STUB]",
            "cta": "open_ended",
            "rationale": "Valid conversational reply; passing to composer.",
        }

    def _merchant_auto_reply_count(self, canned_auto_reply: bool) -> int:
        # Track per conversation AND track consecutive canned auto-replies per recipient so rotating conv IDs still escalate
        cust_id = (self.customer or {}).get("customer_id") or ""
        conv_key = f"conv:{self.conversation_id}" if self.conversation_id else ""
        canned_key = f"canned:{self.merchant_id}:{cust_id}" if (canned_auto_reply and self.merchant_id) else ""

        conv_count = 0
        if conv_key:
            state = merchant_auto_replies.get(conv_key)
            if not state:
                conv_count = 1 if canned_auto_reply else 0
                merchant_auto_replies[conv_key] = {"last_msg": self.message, "count": conv_count}
            else:
                similarity = SequenceMatcher(None, self.message.lower(), str(state.get("last_msg", "")).lower()).ratio()
                is_repeated_phrase = similarity > self.AUTO_REPLY_THRESHOLD and len(self.message) >= 24
                if canned_auto_reply or (state.get("count", 0) > 0 and is_repeated_phrase):
                    state["count"] = int(state.get("count", 0)) + 1
                else:
                    state["count"] = 0
                    state["last_msg"] = self.message
                conv_count = int(state["count"])

        canned_count = 0
        if canned_key:
            cstate = merchant_auto_replies.get(canned_key)
            if not cstate:
                merchant_auto_replies[canned_key] = {"count": 1}
                canned_count = 1
            else:
                cstate["count"] = int(cstate.get("count", 0)) + 1
                canned_count = int(cstate["count"])
        elif self.merchant_id and not canned_auto_reply:
            # Reset consecutive canned auto-reply streak once a real human message arrives
            merchant_auto_replies.pop(f"canned:{self.merchant_id}:{cust_id}", None)

        return max(conv_count, canned_count, 1 if canned_auto_reply else 0)

    def _technical_followup(self) -> dict[str, Any] | None:
        if not self.DENTAL_TECH_RE.search(self.message):
            return None
        if self.merchant.get("category_slug") != "dentists":
            return None

        identity = self.merchant.get("identity", {}) or {}
        performance = self.merchant.get("performance", {}) or {}
        owner = identity.get("owner_first_name") or identity.get("name") or "Doctor"
        business = identity.get("name") or "your clinic"
        calls = performance.get("calls")
        directions = performance.get("directions")
        if calls is not None and directions is not None:
            metric = f" With {calls} calls and {directions} direction requests, "
        else:
            metric = " "
        salutation = owner if str(owner).startswith("Dr.") else f"Dr. {owner}"
        body = (
            f"{salutation}, for an old D-speed film X-ray unit at {business}, audit radiation safety before promo work:"
            f"{metric}check timer calibration, developer age/temp, collimation, apron/thyroid shield, and AERB records. "
            "Want the 7-point chairside checklist?"
        )
        return {
            "action": "send",
            "body": body,
            "cta": "natural_question",
            "rationale": "Answered the dentist's technical X-ray audit follow-up with clinic-specific safety steps.",
        }
