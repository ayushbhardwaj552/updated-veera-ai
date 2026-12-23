import asyncio
import json
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

from bot import compose
from conversation_guard import ConversationGuard
from conversation_handlers import handle_reply, respond
from llm_composer import LLMComposer
from state_store import merchant_auto_replies
from validator import ResponseValidator


class TestValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = ResponseValidator()

    def test_clamp_preserves_sentence_boundaries_and_cta(self) -> None:
        long_text = (
            "Rohan, 14 Indiranagar reviews flag late delivery across 310 delivery orders in 30d. "
            "One customer noted food arrived cold during weekend rain. "
            "Your 20% Off Combos offer is active to protect repeat orders and boost conversion. "
            "I already drafted a 2-line review reply and delivery ETA update. "
            "Reply YES to paste both, or STOP."
        )
        clamped = self.validator.clamp_body(long_text)
        self.assertLessEqual(len(clamped), 320)
        self.assertTrue(clamped.endswith("Reply YES to paste both, or STOP."))
        self.assertNotIn("..", clamped)

    def test_strips_urls_and_generic_preamble(self) -> None:
        raw = {
            "action": "send",
            "body": "Hi there, check https://example.com/offer for Dental Cleaning @ ₹299. Reply YES or STOP.",
            "cta": "binary_yes_stop",
            "rationale": "Test.",
        }
        enforced = self.validator.enforce_rubric(raw, {})
        self.assertNotIn("https://", enforced["body"])
        self.assertFalse(enforced["body"].lower().startswith("hi there"))


class TestConversationGuard(unittest.TestCase):
    def setUp(self) -> None:
        merchant_auto_replies.clear()
        self.dentist = {
            "merchant_id": "m_dent",
            "category_slug": "dentists",
            "identity": {"name": "Smile Clinic", "owner_first_name": "Meera"},
            "performance": {"calls": 18, "directions": 45},
            "offers": [{"id": "o1", "title": "Dental Cleaning @ ₹299", "status": "active"}],
        }
        self.restaurant = {
            "merchant_id": "m_rest",
            "category_slug": "restaurants",
            "identity": {"name": "Mylari Cafe", "owner_first_name": "Suresh"},
            "offers": [{"id": "o2", "title": "Lunch Thali @ ₹149", "status": "active"}],
        }

    def test_substring_traps_do_not_misroute(self) -> None:
        for msg in (
            "Can a patient stop by at 5pm?",
            "Don't stop sending updates",
            "I am not sure which combo works",
            "Our cafe camera is down, any tip?",
        ):
            g = ConversationGuard("conv_trap", "m_rest", msg, [], merchant=self.restaurant)
            res = g.route()
            self.assertNotEqual(res.get("action"), "end", f"Unexpected end for {msg!r}")

    def test_all_intent_categories(self) -> None:
        cases = [
            ("c1", "STOP messaging me", "end", True),
            ("c2", "Help me file GST returns", "end", False),
            ("c3", "Yes, actually cancel my appointment", "send", False),
            ("c4", "Can we reschedule to Friday evening?", "send", False),
            ("c5", "Busy right now, ping me next week", "wait", False),
            ("c6", "No thanks, skip this", "end", False),
            ("c7", "1", "send", False),
            ("c8", "Discount is too expensive for our margin", "send", False),
            ("c9", "???", "send", False),
            ("c10", "Yes, go ahead", "send", False),
        ]
        for cid, msg, exp_action, exp_opt_out in cases:
            g = ConversationGuard(cid, "m_rest", msg, [], merchant=self.restaurant)
            res = g.route()
            self.assertEqual(res.get("action"), exp_action, f"Failed on {msg!r}: {res}")
            if exp_opt_out:
                self.assertTrue(res.get("opt_out"))

    def test_dental_tech_and_auto_reply_isolation(self) -> None:
        g = ConversationGuard("c_xray", "m_dent", "Old D-speed X-ray unit, any AERB check?", [], merchant=self.dentist)
        res = g.route()
        self.assertEqual(res["action"], "send")
        self.assertIn("AERB", res["body"])

        # Auto-reply escalation on conv_a must not affect conv_b on same merchant
        for expected in ("send", "wait", "end"):
            res_a = ConversationGuard("conv_a", "m_dent", "Thank you for contacting us, out of office.", [], merchant=self.dentist).route()
            self.assertEqual(res_a["action"], expected)

        res_b = ConversationGuard("conv_b", "m_dent", "Okay thanks", [], merchant=self.dentist).route()
        self.assertEqual(res_b["action"], "send")

    def test_conversation_handlers_never_return_stub(self) -> None:
        res = respond({"merchant": self.restaurant, "history": []}, "Which thali should we push?")
        self.assertEqual(res["action"], "send")
        self.assertNotIn("[LLM COMPOSE STUB]", res["body"])


class TestLLMComposer(unittest.TestCase):
    def setUp(self) -> None:
        self.composer = LLMComposer(provider="gemini", timeout_seconds=5.0)

    def test_window_days_null_does_not_produce_noned(self) -> None:
        merchant = {
            "merchant_id": "m1",
            "category_slug": "restaurants",
            "identity": {"name": "Audit Bistro", "locality": "Indiranagar", "owner_first_name": "Rohan"},
            "performance": {"window_days": None, "views": 1200, "calls": 45, "ctr": 0.042},
        }
        brief = self.composer._merchant_fact_brief(merchant["identity"], merchant["performance"], {}, merchant)
        joined = " ".join(brief)
        self.assertNotIn("Noned", joined)
        self.assertIn("4.2% CTR", joined)
        self.assertIn("in 30d", joined)

    def test_rejects_expired_offers_and_selects_relevant_offer(self) -> None:
        now = datetime(2026, 4, 26, 10, 0, tzinfo=timezone.utc)
        merchant = {
            "merchant_id": "m_sal",
            "category_slug": "salons",
            "identity": {"name": "Glow Salon"},
            "offers": [
                {"id": "o1", "title": "Expired Offer @ ₹99", "status": "expired", "ended": "2026-02-01"},
                {"id": "o2", "title": "Old Active Ended", "status": "active", "ended": "2026-03-01"},
                {"id": "o3", "title": "Haircut @ ₹199", "status": "active"},
                {"id": "o4", "title": "Bridal Trial @ ₹999", "status": "active"},
            ],
        }
        selected = self.composer._select_offer(merchant, {"kind": "wedding_package_followup", "payload": {}}, now=now)
        self.assertEqual(selected, "Bridal Trial @ ₹999")

    def test_llm_json_parsing_and_fallback_on_missing_key_or_timeout(self) -> None:
        raw = '```json\n{"action":"send","body":"Dr. Meera, visit https://bad.url for 20% recall lift. Reply YES or STOP.","cta":"binary_yes_stop","rationale":"Grounded."}\n```'
        parsed = self.composer._parse_action(raw)
        enforced = ResponseValidator().enforce_rubric(parsed, {})
        self.assertNotIn("https://", enforced["body"])

        # Missing API key falls back gracefully without crashing
        saved = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        try:
            comp = LLMComposer(provider="gemini", max_retries=0)
            cat = {"slug": "dentists"}
            merch = {"merchant_id": "m1", "category_slug": "dentists", "identity": {"name": "Bright Dental", "owner_first_name": "Meera", "locality": "Delhi"}, "performance": {"views": 500, "calls": 10, "ctr": 0.02}}
            trig = {"id": "t1", "scope": "merchant", "kind": "custom_untemplated_signal", "merchant_id": "m1", "payload": {"metric": "calls"}}
            out = asyncio.run(comp.generate_action(cat, merch, trig, None, []))
            self.assertEqual(out["action"], "send")
            self.assertIn("Dr. Meera", out["body"])
            self.assertLessEqual(len(out["body"]), 320)
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_llm_timeout_and_rate_limit_fallback(self) -> None:
        comp = LLMComposer(provider="gemini", max_retries=1, timeout_seconds=2.0)
        cat = {"slug": "restaurants"}
        merch = {"merchant_id": "m2", "category_slug": "restaurants", "identity": {"name": "Bistro", "owner_first_name": "Raj"}, "offers": [{"id": "o1", "title": "Lunch Thali @ ₹149", "status": "active"}]}
        with patch.object(comp, "_call_llm", new=AsyncMock(side_effect=asyncio.TimeoutError())):
            out = asyncio.run(comp.generate_action(cat, merch, {}, None, [{"from": "merchant", "msg": "Which promo?", "turn": 1}], mode="reply"))
            self.assertEqual(out["action"], "send")
            self.assertIn("Lunch Thali @ ₹149", out["body"])

    def test_bot_compose_adapter(self) -> None:
        saved_skip = os.environ.get("VERA_SKIP_DOTENV")
        saved_keys = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        os.environ["VERA_SKIP_DOTENV"] = "1"
        try:
            out = compose(
                {"slug": "restaurants"},
                {"merchant_id": "m3", "category_slug": "restaurants", "identity": {"name": "Spice Hub", "locality": "HSR", "owner_first_name": "Kiran"}, "performance": {"views": 900, "calls": 20, "ctr": 0.03}},
                {"id": "trg_1", "scope": "merchant", "kind": "curious_ask_due", "merchant_id": "m3", "suppression_key": "sup_1", "payload": {}},
            )
            self.assertEqual(out["send_as"], "vera")
            self.assertEqual(out["suppression_key"], "sup_1")
            self.assertLessEqual(len(out["body"]), 320)
        finally:
            if saved_skip is None:
                os.environ.pop("VERA_SKIP_DOTENV", None)
            else:
                os.environ["VERA_SKIP_DOTENV"] = saved_skip
            for k, v in saved_keys.items():
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
