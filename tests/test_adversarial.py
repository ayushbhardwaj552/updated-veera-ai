import json
import os
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from main import app


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FALLBACK_MARKERS = (
    "LLM timeout fallback",
    "Stub for",
    "[LLM COMPOSE STUB]",
    "I found one relevant update in your context, but I need to verify the exact wording before sending.",
)


class TestAdversarialAndDatasets(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_skip = os.environ.get("VERA_SKIP_DOTENV")
        os.environ["VERA_SKIP_DOTENV"] = "1"
        self._saved_keys = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        self.client = TestClient(app)
        self.client.post("/v1/teardown")

    def tearDown(self) -> None:
        self.client.post("/v1/teardown")
        if self._saved_skip is None:
            os.environ.pop("VERA_SKIP_DOTENV", None)
        else:
            os.environ["VERA_SKIP_DOTENV"] = self._saved_skip
        for k, v in self._saved_keys.items():
            if v is not None:
                os.environ[k] = v

    def test_canonical_30_pairs_all_valid(self) -> None:
        pairs = json.loads((PROJECT_ROOT / "static" / "demo_pairs.json").read_text(encoding="utf-8"))["pairs"]
        self.assertEqual(len(pairs), 30)
        ts = "2026-04-26T10:00:00Z"
        for p in pairs:
            self.client.post("/v1/context", json={"scope": "category", "context_id": p["category"]["slug"], "version": 1, "delivered_at": ts, "payload": p["category"]})
            self.client.post("/v1/context", json={"scope": "merchant", "context_id": p["merchant"]["merchant_id"], "version": 1, "delivered_at": ts, "payload": p["merchant"]})
            if p.get("customer"):
                self.client.post("/v1/context", json={"scope": "customer", "context_id": p["customer"]["customer_id"], "version": 1, "delivered_at": ts, "payload": p["customer"]})
            self.client.post("/v1/context", json={"scope": "trigger", "context_id": p["trigger"]["id"], "version": 1, "delivered_at": ts, "payload": p["trigger"]})

        for p in pairs:
            resp = self.client.post("/v1/tick", json={"now": ts, "available_triggers": [p["trigger"]["id"]]})
            self.assertEqual(resp.status_code, 200)
            actions = resp.json()["actions"]
            self.assertEqual(len(actions), 1, f"{p['test_id']} returned {actions}")
            act = actions[0]
            body = act["body"]
            self.assertTrue(body.strip())
            self.assertLessEqual(len(body), 320, f"{p['test_id']} body too long: {len(body)}")
            self.assertNotIn("http://", body.lower())
            self.assertNotIn("https://", body.lower())
            self.assertNotIn("Noned", body)
            self.assertEqual(act["send_as"], p["send_as"])
            self.assertTrue(act["suppression_key"])
            for m in FALLBACK_MARKERS:
                self.assertNotIn(m, body)
                self.assertNotIn(m, act["rationale"])

    def test_expanded_100_pairs_respect_optouts_and_invariants(self) -> None:
        pairs = json.loads((PROJECT_ROOT / "static" / "expanded_triggers.json").read_text(encoding="utf-8"))["pairs"]
        self.assertEqual(len(pairs), 100)
        ts = "2026-04-26T10:00:00Z"
        for p in pairs:
            self.client.post("/v1/context", json={"scope": "category", "context_id": p["category"]["slug"], "version": 1, "delivered_at": ts, "payload": p["category"]})
            self.client.post("/v1/context", json={"scope": "merchant", "context_id": p["merchant"]["merchant_id"], "version": 1, "delivered_at": ts, "payload": p["merchant"]})
            if p.get("customer"):
                self.client.post("/v1/context", json={"scope": "customer", "context_id": p["customer"]["customer_id"], "version": 1, "delivered_at": ts, "payload": p["customer"]})
            self.client.post("/v1/context", json={"scope": "trigger", "context_id": p["trigger"]["id"], "version": 1, "delivered_at": ts, "payload": p["trigger"]})

        for p in pairs:
            resp = self.client.post("/v1/tick", json={"now": ts, "available_triggers": [p["trigger"]["id"]]})
            self.assertEqual(resp.status_code, 200)
            actions = resp.json()["actions"]
            opted_out = bool(p.get("customer") and (p["customer"].get("preferences") or {}).get("reminder_opt_in") is False)
            if opted_out:
                self.assertEqual(actions, [], f"{p['test_id']} sent to opted-out customer!")
            else:
                self.assertEqual(len(actions), 1, f"{p['test_id']} returned empty actions")
                body = actions[0]["body"]
                self.assertLessEqual(len(body), 320)
                self.assertNotIn("Noned", body)
                self.assertEqual(actions[0]["send_as"], p["send_as"])

    def test_sparse_merchant_and_malformed_inputs(self) -> None:
        ts = "2026-04-26T10:00:00Z"
        self.client.post("/v1/context", json={"scope": "category", "context_id": "restaurants", "version": 1, "delivered_at": ts, "payload": {"slug": "restaurants"}})
        self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_sparse", "version": 1, "delivered_at": ts, "payload": {"merchant_id": "m_sparse", "category_slug": "restaurants", "identity": {"name": "Minimal Cafe"}}})
        self.client.post("/v1/context", json={"scope": "trigger", "context_id": "t_sparse", "version": 1, "delivered_at": ts, "payload": {"id": "t_sparse", "scope": "merchant", "kind": "milestone_reached", "merchant_id": "m_sparse", "suppression_key": "sup_sp"}})

        r = self.client.post("/v1/tick", json={"now": ts, "available_triggers": ["t_sparse"]})
        self.assertEqual(r.status_code, 200)
        body = r.json()["actions"][0]["body"]
        self.assertIn("Minimal Cafe", body)
        self.assertNotIn("None", body)

        # Malformed context and reply inputs return 400
        bad_ctx = self.client.post("/v1/context", json={"scope": "invalid", "context_id": "x", "version": 1, "delivered_at": ts, "payload": {}})
        self.assertEqual(bad_ctx.status_code, 400)
        bad_reply = self.client.post("/v1/reply", json={"conversation_id": "c", "from_role": "merchant", "message": "hi", "received_at": ts, "turn_number": -1})
        self.assertEqual(bad_reply.status_code, 400)


if __name__ == "__main__":
    unittest.main()
