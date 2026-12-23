import os
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from main import app, composer


class TestAPIIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_skip = os.environ.get("VERA_SKIP_DOTENV")
        os.environ["VERA_SKIP_DOTENV"] = "1"
        self._saved_keys = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        self.client = TestClient(app)
        self.client.post("/v1/teardown")
        self.now = "2026-04-26T10:00:00Z"

    def tearDown(self) -> None:
        self.client.post("/v1/teardown")
        if self._saved_skip is None:
            os.environ.pop("VERA_SKIP_DOTENV", None)
        else:
            os.environ["VERA_SKIP_DOTENV"] = self._saved_skip
        for k, v in self._saved_keys.items():
            if v is not None:
                os.environ[k] = v

    def test_health_metadata_docs_and_cors(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/v1/healthz").status_code, 200)
        self.assertEqual(self.client.get("/v1/metadata").status_code, 200)
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertEqual(self.client.get("/openapi.json").status_code, 200)
        opt = self.client.options(
            "/v1/context",
            headers={"Origin": "https://example.com", "Access-Control-Request-Method": "POST"},
        )
        self.assertIn(opt.status_code, (200, 204))
        self.assertEqual(opt.headers.get("access-control-allow-origin"), "*")

    def test_versioning_and_category_slug_resolution(self) -> None:
        r1 = self.client.post("/v1/context", json={
            "scope": "category", "context_id": "cat_id_not_slug", "version": 2, "delivered_at": self.now,
            "payload": {"slug": "restaurants", "display_name": "Restaurants"},
        })
        self.assertEqual(r1.status_code, 200)
        stale = self.client.post("/v1/context", json={
            "scope": "category", "context_id": "cat_id_not_slug", "version": 1, "delivered_at": self.now,
            "payload": {"slug": "restaurants"},
        })
        self.assertEqual(stale.status_code, 409)

        self.client.post("/v1/context", json={
            "scope": "merchant", "context_id": "m_int", "version": 1, "delivered_at": self.now,
            "payload": {"merchant_id": "m_int", "category_slug": "restaurants", "identity": {"name": "Int Cafe", "owner_first_name": "Raj", "locality": "Koramangala"}},
        })
        self.client.post("/v1/context", json={
            "scope": "trigger", "context_id": "t_int", "version": 1, "delivered_at": self.now,
            "payload": {"id": "t_int", "scope": "merchant", "kind": "curious_ask_due", "merchant_id": "m_int", "suppression_key": "sup_int"},
        })
        tick = self.client.post("/v1/tick", json={"now": self.now, "available_triggers": ["t_int"]})
        self.assertEqual(tick.status_code, 200)
        self.assertEqual(len(tick.json()["actions"]), 1)

        # Duplicate suppression check
        tick2 = self.client.post("/v1/tick", json={"now": self.now, "available_triggers": ["t_int"]})
        self.assertEqual(tick2.json()["actions"], [])

    def test_urgency_prioritization_expiry_optout_and_cooldown(self) -> None:
        self.client.post("/v1/context", json={"scope": "category", "context_id": "gyms", "version": 1, "delivered_at": self.now, "payload": {"slug": "gyms"}})
        self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_gym", "version": 1, "delivered_at": self.now, "payload": {"merchant_id": "m_gym", "category_slug": "gyms", "identity": {"name": "Iron Gym", "owner_first_name": "Vikram"}}})
        self.client.post("/v1/context", json={"scope": "customer", "context_id": "c_optout", "version": 1, "delivered_at": self.now, "payload": {"customer_id": "c_optout", "merchant_id": "m_gym", "identity": {"name": "Neha"}, "preferences": {"reminder_opt_in": False}}})

        # Expired trigger, opted-out customer trigger, low urgency, high urgency
        triggers = [
            {"id": "t_exp", "scope": "merchant", "kind": "milestone_reached", "merchant_id": "m_gym", "urgency": 5, "expires_at": "2026-04-01T00:00:00Z", "suppression_key": "s_exp"},
            {"id": "t_opt", "scope": "customer", "kind": "recall_due", "merchant_id": "m_gym", "customer_id": "c_optout", "urgency": 5, "suppression_key": "s_opt"},
            {"id": "t_low", "scope": "merchant", "kind": "milestone_reached", "merchant_id": "m_gym", "urgency": 1, "suppression_key": "s_low"},
            {"id": "t_high", "scope": "merchant", "kind": "perf_spike", "merchant_id": "m_gym", "urgency": 5, "suppression_key": "s_high"},
        ]
        for t in triggers:
            self.client.post("/v1/context", json={"scope": "trigger", "context_id": t["id"], "version": 1, "delivered_at": self.now, "payload": t})

        res = self.client.post("/v1/tick", json={"now": self.now, "available_triggers": ["t_exp", "t_opt", "t_low", "t_high"]})
        actions = res.json()["actions"]
        self.assertEqual([a["trigger_id"] for a in actions], ["t_high", "t_low"])

        # Busy reply triggers cooldown, suppressing future ticks until wait window expires
        busy = self.client.post("/v1/reply", json={
            "conversation_id": "conv_busy", "merchant_id": "m_gym", "from_role": "merchant",
            "message": "Busy right now, ping me later", "received_at": self.now, "turn_number": 1,
        })
        self.assertEqual(busy.json()["action"], "wait")

        self.client.post("/v1/context", json={"scope": "trigger", "context_id": "t_after_wait", "version": 1, "delivered_at": self.now, "payload": {"id": "t_after_wait", "scope": "merchant", "kind": "curious_ask_due", "merchant_id": "m_gym", "suppression_key": "s_wait"}})
        blocked = self.client.post("/v1/tick", json={"now": "2026-04-26T11:00:00Z", "available_triggers": ["t_after_wait"]})
        self.assertEqual(blocked.json()["actions"], [])
        allowed = self.client.post("/v1/tick", json={"now": "2026-04-26T16:00:00Z", "available_triggers": ["t_after_wait"]})
        self.assertEqual(len(allowed.json()["actions"]), 1)

    def test_reply_ended_conversation_and_mocked_llm_reply(self) -> None:
        self.client.post("/v1/context", json={"scope": "category", "context_id": "salons", "version": 1, "delivered_at": self.now, "payload": {"slug": "salons"}})
        self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_sal", "version": 1, "delivered_at": self.now, "payload": {"merchant_id": "m_sal", "category_slug": "salons", "identity": {"name": "Lush Salon", "owner_first_name": "Renu"}, "offers": [{"id": "o1", "title": "Hair Spa @ ₹499", "status": "active"}]}})

        # Mocked LLM JSON reply works cleanly
        mock_json = '{"action":"send","body":"Renu, Hair Spa @ ₹499 is ideal for weekend salon bookings. Want me to draft the post?","cta":"natural_question","rationale":"Answers question using active offer."}'
        with patch.object(composer, "_call_llm_with_timeout", new=AsyncMock(return_value=mock_json)):
            r = self.client.post("/v1/reply", json={
                "conversation_id": "conv_llm", "merchant_id": "m_sal", "from_role": "merchant",
                "message": "Which service should we promote this weekend?", "received_at": self.now, "turn_number": 1,
            })
            self.assertEqual(r.status_code, 200)
            self.assertIn("Hair Spa @ ₹499", r.json()["body"])

        # Opt-out closes conversation permanently
        end_r = self.client.post("/v1/reply", json={
            "conversation_id": "conv_end", "merchant_id": "m_sal", "from_role": "merchant",
            "message": "STOP messaging me", "received_at": self.now, "turn_number": 1,
        })
        self.assertEqual(end_r.json()["action"], "end")
        follow_r = self.client.post("/v1/reply", json={
            "conversation_id": "conv_end", "merchant_id": "m_sal", "from_role": "merchant",
            "message": "Yes go ahead", "received_at": self.now, "turn_number": 2,
        })
        self.assertEqual(follow_r.json()["action"], "end")


if __name__ == "__main__":
    unittest.main()
