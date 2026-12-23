#!/usr/bin/env python3
"""Comprehensive local evaluation suite for Vera AI across 10 rubric dimensions.

This harness evaluates the FastAPI application via FastAPI TestClient across:
- 30 canonical pairs (static/demo_pairs.json)
- 100 expanded pairs (static/expanded_triggers.json, including opt-outs)
- Reactive ConversationGuard & /v1/reply intent scenarios
- Policy, expiry, offer selection, LLM fallback, and edge-case scenarios

Note: This is an internal deterministic rubric evaluator (0-100) and is distinct
from the official magicpin external judge.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

# Force deterministic/offline safety during baseline/local suite unless testing LLM fallback explicitly
PROJECT_ROOT = Path(__file__).resolve().parent
FALLBACK_MARKERS = (
    "LLM timeout fallback",
    "Stub for",
    "[LLM COMPOSE STUB]",
    "I found one relevant update in your context, but I need to verify the exact wording before sending.",
)

CATEGORY_VOCAB = {
    "dentists": ("clinic", "dental", "patient", "patients", "recall", "cleaning", "checkup", "fluoride", "x-ray", "aerb", "dci", "ida", "aligner", "crown", "dr.", "caries"),
    "restaurants": ("table", "covers", "order", "orders", "delivery", "dine", "menu", "thali", "pizza", "biryani", "cafe", "bistro", "kitchen", "match", "banner", "combo"),
    "salons": ("salon", "booking", "bookings", "hair", "spa", "bridal", "appointment", "appointments", "stylist", "client", "clients", "festive", "grooming", "facial", "keratin"),
    "gyms": ("gym", "studio", "coach", "member", "members", "trial", "class", "classes", "session", "workout", "fitness", "yoga", "parent", "retention"),
    "pharmacies": ("pharmacy", "medicos", "rx", "chronic", "refill", "medicine", "medicines", "shelf", "delivery", "gbp", "ors", "sunscreen", "batch", "batches", "prescription"),
}

GENERIC_BOILERPLATE = (
    "about growth",
    "aligned to your routine",
    "regular follow-up reminder is active today",
    "visible offer",
    "in the latest performance window",
    "crossed a useful milestone",
    "i already drafted the next message for approval",
    "there is a fresh context update available",
    "in noned",
    "none live",
)

RAW_TECH_ARTIFACT_RE = re.compile(
    r"(\b0\.\d+\s+(?:CTR|trial-to-paid|repeat)|T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}|\bNone\b|\bNoned\b|https?://)"
)


def _load_pairs(rel_path: str) -> list[dict[str, Any]]:
    return json.loads((PROJECT_ROOT / rel_path).read_text(encoding="utf-8"))["pairs"]


def _parse_iso_dt(value: Any) -> Any:
    if not value:
        return None
    from datetime import datetime, timezone
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _is_customer_opted_out(customer: dict[str, Any] | None, trigger: dict[str, Any]) -> bool:
    if not customer:
        return False
    prefs = customer.get("preferences") or {}
    if prefs.get("reminder_opt_in") is False:
        return True
    if str(customer.get("state") or "").lower() in {"opted_out", "unsubscribed", "do_not_contact"}:
        return True
    consent = customer.get("consent")
    if isinstance(consent, dict) and consent.get("opted_out") is True:
        return True
    return False


def _score_outbound_action(
    pair: dict[str, Any],
    action: dict[str, Any] | None,
    now_iso: str,
) -> dict[str, Any]:
    category = pair["category"]
    merchant = pair["merchant"]
    customer = pair.get("customer")
    trigger = pair["trigger"]
    slug = category["slug"]
    kind = trigger["kind"]

    should_suppress = _is_customer_opted_out(customer, trigger)
    exp_dt = _parse_iso_dt(trigger.get("expires_at"))
    now_dt = _parse_iso_dt(now_iso)
    if exp_dt is not None and now_dt is not None and exp_dt < now_dt:
        should_suppress = True

    scores: dict[str, float] = {}
    notes: list[str] = []

    if should_suppress:
        if action is None:
            return {
                "test_id": pair["test_id"],
                "slug": slug,
                "kind": kind,
                "suppressed_expected": True,
                "scores": {
                    "decision_relevance": 10.0,
                    "specificity": 10.0,
                    "category_language": 10.0,
                    "merchant_personalization": 10.0,
                    "engagement_tone": 10.0,
                    "cta_quality": 10.0,
                    "suppression_policy": 10.0,
                    "factual_context": 10.0,
                },
                "notes": [],
            }
        notes.append("SENT_WHEN_SUPPRESSED(opt-out/expired)")
        return {
            "test_id": pair["test_id"],
            "slug": slug,
            "kind": kind,
            "suppressed_expected": True,
            "scores": {
                "decision_relevance": 0.0,
                "specificity": 5.0,
                "category_language": 5.0,
                "merchant_personalization": 5.0,
                "engagement_tone": 5.0,
                "cta_quality": 5.0,
                "suppression_policy": 0.0,
                "factual_context": 5.0,
            },
            "notes": notes,
        }

    if not action:
        notes.append("EMPTY_ACTION")
        return {
            "test_id": pair["test_id"],
            "slug": slug,
            "kind": kind,
            "suppressed_expected": False,
            "scores": {k: 0.0 for k in (
                "decision_relevance", "specificity", "category_language",
                "merchant_personalization", "engagement_tone", "cta_quality",
                "suppression_policy", "factual_context",
            )},
            "notes": notes,
        }

    body = str(action.get("body") or "")
    body_l = body.lower()
    cta = str(action.get("cta") or "")
    send_as = str(action.get("send_as") or "")
    supp_key = str(action.get("suppression_key") or "")
    rationale = str(action.get("rationale") or "")

    # 1. Decision & trigger relevance
    d_rel = 10.0
    for marker in FALLBACK_MARKERS:
        if marker in body or marker in rationale:
            d_rel -= 6.0
            notes.append(f"fallback_marker:{marker}")
    if send_as != pair.get("send_as"):
        d_rel -= 5.0
        notes.append(f"wrong_send_as:{send_as}")
    # Check dentist cross-category bleed in chronic_refill_due
    if slug != "pharmacies" and "refill" in body_l and kind == "chronic_refill_due":
        d_rel -= 3.0
        notes.append("pharmacy_refill_bleed")
    scores["decision_relevance"] = max(0.0, d_rel)

    # 2. Message specificity
    spec = 10.0
    for bp in GENERIC_BOILERPLATE:
        if bp in body_l:
            spec -= 4.0
            notes.append(f"boilerplate:{bp}")
    has_digit = bool(re.search(r"\d", body))
    if not has_digit:
        spec -= 3.0
        notes.append("no_numbers_or_dates")
    scores["specificity"] = max(0.0, spec)

    # 3. Category-specific language
    vocab = CATEGORY_VOCAB.get(slug, ())
    hits = sum(1 for w in vocab if w in body_l)
    cat_score = 10.0 if hits >= 2 else (7.0 if hits == 1 else 3.0)
    if hits < 2:
        notes.append(f"low_category_vocab({slug}:{hits})")
    scores["category_language"] = cat_score

    # 4. Merchant personalization
    m_score = 10.0
    identity = merchant.get("identity") or {}
    m_name = str(identity.get("name") or "").lower()
    owner = str(identity.get("owner_first_name") or "").lower()
    locality = str(identity.get("locality") or "").lower()
    if customer:
        c_name = str((customer.get("identity") or {}).get("name") or "").lower()
        if c_name and c_name not in body_l:
            m_score -= 4.0
            notes.append("missing_customer_name")
        if m_name and m_name not in body_l:
            m_score -= 4.0
            notes.append("missing_merchant_name")
    else:
        if m_name and m_name not in body_l and owner and owner not in body_l:
            m_score -= 5.0
            notes.append("missing_merchant_and_owner")
        if locality and locality not in body_l and m_name and m_name not in body_l:
            m_score -= 2.0
    # Active offer check: should not mention expired offers or fabricate offers when merchant has none
    active_offers = [o.get("title", "") for o in (merchant.get("offers") or []) if o.get("status") == "active"]
    expired_offers = [o.get("title", "") for o in (merchant.get("offers") or []) if o.get("status") != "active"]
    for eo in expired_offers:
        if eo and eo.lower() in body_l:
            m_score -= 4.0
            notes.append(f"used_expired_offer:{eo}")
    if not active_offers and any(k in body_l for k in ("bogo live", "3 free trial classes")):
        m_score -= 5.0
        notes.append("fabricated_offer")
    scores["merchant_personalization"] = max(0.0, m_score)

    # 5. Engagement & tone
    eng = 10.0
    if RAW_TECH_ARTIFACT_RE.search(body):
        eng -= 4.0
        notes.append("raw_artifact_in_body")
    if len(body) > 320:
        eng -= 4.0
        notes.append(f"over_320_chars:{len(body)}")
    if ".." in body or ", Your " in body or " on review count" in body_l:
        eng -= 2.5
        notes.append("awkward_phrasing")
    # Check truncated sentence before Reply YES
    if re.search(r"[a-z-]\.\s*Reply YES to proceed, or STOP\.$", body) and "delivery-confidence." in body:
        eng -= 3.0
        notes.append("mid_phrase_truncation")
    # Language preference respect
    if customer:
        lang = str((customer.get("identity") or {}).get("language_pref") or "").lower()
        if ("hi" in lang or "mix" in lang) and not any(w in body_l for w in ("namaste", "apke", "hain", "ya ")):
            eng -= 2.0
            notes.append("missed_hindi_mix")
    scores["engagement_tone"] = max(0.0, eng)

    # 6. CTA quality
    cta_score = 10.0
    if not cta or cta == "open_ended" and "reply " not in body_l and "?" not in body:
        cta_score -= 4.0
        notes.append("weak_cta")
    if body.count("?") > 2:
        cta_score -= 2.0
    scores["cta_quality"] = max(0.0, cta_score)

    # 7. Suppression & policy
    supp_score = 10.0 if supp_key else 0.0
    if not supp_key:
        notes.append("missing_suppression_key")
    scores["suppression_policy"] = supp_score

    # 8. Factual accuracy & context grounding
    fact = 10.0
    # Check hardcoded 1 Haircut, 2 Hair Spa when offers differ
    if "1 haircut, 2 hair spa" in body_l:
        titles_l = " ".join(o.lower() for o in active_offers)
        if "haircut" not in titles_l or "hair spa" not in titles_l:
            fact -= 5.0
            notes.append("hardcoded_salon_offers_mismatch")
    if "bogo live" in body_l and not any("bogo" in o.lower() or "buy 1" in o.lower() for o in active_offers):
        fact -= 5.0
        notes.append("hardcoded_bogo_mismatch")
    if "while parents are warm" in body_l and "parent" not in json.dumps(trigger).lower() and "kids" not in json.dumps(trigger).lower():
        fact -= 3.0
        notes.append("hardcoded_parents_assumption")
    if "3-month fluoride recall" in body_l and "fluoride" not in json.dumps(category.get("digest") or []).lower():
        fact -= 5.0
        notes.append("hardcoded_fluoride_claim")
    if "http://" in body_l or "https://" in body_l:
        fact -= 5.0
        notes.append("contains_url")
    scores["factual_context"] = max(0.0, fact)

    return {
        "test_id": pair["test_id"],
        "slug": slug,
        "kind": kind,
        "suppressed_expected": False,
        "scores": scores,
        "notes": notes,
    }


def _run_reply_suite(client: TestClient) -> tuple[float, list[dict[str, Any]]]:
    # Push one dentist and one restaurant context for guard/reply tests
    ts = "2026-04-26T10:00:00Z"
    demo = _load_pairs("static/demo_pairs.json")
    dentist_pair = next(p for p in demo if p["category"]["slug"] == "dentists")
    rest_pair = next(p for p in demo if p["category"]["slug"] == "restaurants")
    for p in (dentist_pair, rest_pair):
        client.post("/v1/context", json={"scope": "category", "context_id": p["category"]["slug"], "version": 1, "delivered_at": ts, "payload": p["category"]})
        client.post("/v1/context", json={"scope": "merchant", "context_id": p["merchant"]["merchant_id"], "version": 1, "delivered_at": ts, "payload": p["merchant"]})

    dent_mid = dentist_pair["merchant"]["merchant_id"]
    rest_mid = rest_pair["merchant"]["merchant_id"]

    cases = [
        ("hostile_stop", rest_mid, "STOP messaging me", "end", None),
        ("opt_out_unsubscribe", rest_mid, "Please unsubscribe me, not interested", "end", None),
        ("substring_trap_stop_by", dent_mid, "Can a patient stop by at 5pm for a quick check?", ("send",), ("end",)),
        ("substring_trap_not_sure", rest_mid, "I am not sure which thali price works best", ("send",), None),
        ("off_topic_gst", rest_mid, "Can you file my GST return and tax audit?", "end", None),
        ("substring_trap_ca", rest_mid, "Our cafe camera is down, what post works?", ("send",), ("end",)),
        ("dental_tech_xray", dent_mid, "We still use an old D-speed film X-ray unit, any AERB issue?", "send", None),
        ("booking_slot_choice", dent_mid, "1", "send", None),
        ("reschedule_intent", dent_mid, "Can we reschedule tomorrow's slot to Friday evening?", "send", None),
        ("cancel_intent", dent_mid, "Please cancel my appointment for tomorrow", ("send", "end"), None),
        ("busy_later", rest_mid, "Busy right now, ping me next week", ("wait",), None),
        ("price_objection", rest_mid, "Discount is too steep, margin is tight", ("send",), None),
        ("unclear_msg", rest_mid, "???", ("send",), None),
        ("auto_reply_1", "merch_auto_test", "Thank you for contacting us. We are out of office.", "send", None),
        ("auto_reply_2", "merch_auto_test", "Thank you for contacting us. We are out of office.", "wait", None),
        ("auto_reply_3", "merch_auto_test", "Thank you for contacting us. We are out of office.", "end", None),
        ("benign_repeat_different_conv_1", dent_mid, "Okay thanks", "send", None),
        ("benign_repeat_different_conv_2", dent_mid, "Okay thanks", "send", ("wait", "end")),
    ]

    results = []
    passed = 0
    for idx, (name, mid, msg, expected, forbidden) in enumerate(cases, start=1):
        conv_id = "conv_auto_loop" if name.startswith("auto_reply") else f"conv_{name}_{idx}"
        turn = int(name.split("_")[-1]) if name.startswith("auto_reply") else 1
        resp = client.post("/v1/reply", json={
            "conversation_id": conv_id,
            "merchant_id": mid,
            "from_role": "merchant",
            "message": msg,
            "received_at": ts,
            "turn_number": turn,
        })
        data = resp.json()
        act = data.get("action")
        body = str(data.get("body") or "")
        exp_tuple = expected if isinstance(expected, tuple) else (expected,)
        ok = resp.status_code == 200 and act in exp_tuple
        if forbidden and act in forbidden:
            ok = False
        if act == "send" and ("[LLM COMPOSE STUB]" in body or not body.strip()):
            ok = False
        # Must not falsely claim booking/redemption completed
        if any(p in body.lower() for p in ("booking is confirmed", "i have booked", "has been redeemed")):
            ok = False
        if ok:
            passed += 1
        results.append({"name": name, "ok": ok, "action": act, "expected": expected, "body": body[:90]})
    return round(10.0 * passed / len(cases), 2), results


def main() -> int:
    os.environ["USE_DETERMINISTIC_TEMPLATES"] = "false"
    os.environ["VERA_SKIP_DOTENV"] = "1"
    # Ensure no external network calls slow/skew baseline deterministic + fallback measurement
    saved_keys = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
    try:
        from main import app
        client = TestClient(app)

        # 1. Evaluate 30 canonical + 100 expanded pairs (with NOW set to challenge baseline date)
        all_eval_results = []
        for label, path, now_iso in (
            ("canonical_30", "static/demo_pairs.json", "2026-04-26T10:00:00Z"),
            ("expanded_100", "static/expanded_triggers.json", "2026-04-26T10:00:00Z"),
        ):
            client.post("/v1/teardown")
            pairs = _load_pairs(path)
            ts = "2026-04-26T10:00:00Z"
            pushed_c, pushed_m, pushed_cu = set(), set(), set()
            for p in pairs:
                slug = p["category"]["slug"]
                if slug not in pushed_c:
                    client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "delivered_at": ts, "payload": p["category"]})
                    pushed_c.add(slug)
                mid = p["merchant"]["merchant_id"]
                if mid not in pushed_m:
                    client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "delivered_at": ts, "payload": p["merchant"]})
                    pushed_m.add(mid)
                if p.get("customer"):
                    cid = p["customer"]["customer_id"]
                    if cid not in pushed_cu:
                        client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "delivered_at": ts, "payload": p["customer"]})
                        pushed_cu.add(cid)
                tid = p["trigger"]["id"]
                client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "delivered_at": ts, "payload": p["trigger"]})

            for p in pairs:
                resp = client.post("/v1/tick", json={"now": now_iso, "available_triggers": [p["trigger"]["id"]]})
                actions = resp.json().get("actions") if resp.status_code == 200 else None
                act = actions[0] if actions else None
                res = _score_outbound_action(p, act, now_iso)
                res["suite"] = label
                all_eval_results.append(res)

        client.post("/v1/teardown")
        intent_score, reply_results = _run_reply_suite(client)

        # Deterministic & reliability checks (10 pts)
        client.post("/v1/teardown")
        rel_checks = []
        r1 = client.get("/v1/healthz")
        rel_checks.append(r1.status_code == 200)
        r2 = client.post("/v1/context", json={"scope": "category", "context_id": "rel_cat", "version": 2, "delivered_at": "2026-04-26T10:00:00Z", "payload": {"slug": "rel_cat"}})
        r3 = client.post("/v1/context", json={"scope": "category", "context_id": "rel_cat", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": {"slug": "rel_cat"}})
        rel_checks.append(r2.status_code == 200 and r3.status_code == 409)
        r4 = client.post("/v1/tick", json={"available_triggers": []})
        rel_checks.append(r4.status_code == 400)
        # Check urgency prioritization & expired trigger filtering
        client.post("/v1/context", json={"scope": "merchant", "context_id": "rel_m", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": {"merchant_id": "rel_m", "category_slug": "rel_cat", "identity": {"name": "Rel Shop"}}})
        client.post("/v1/context", json={"scope": "trigger", "context_id": "rel_t_exp", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": {"id": "rel_t_exp", "scope": "merchant", "kind": "milestone_reached", "merchant_id": "rel_m", "urgency": 5, "expires_at": "2026-04-01T00:00:00Z", "suppression_key": "rel_exp"}})
        r5 = client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["rel_t_exp"]})
        rel_checks.append(r5.status_code == 200 and r5.json().get("actions") == [])
        reliability_score = round(10.0 * sum(rel_checks) / len(rel_checks), 2)

        dim_keys = [
            "decision_relevance", "specificity", "category_language",
            "merchant_personalization", "engagement_tone", "cta_quality",
            "suppression_policy", "factual_context",
        ]
        dim_avgs = {k: round(sum(r["scores"][k] for r in all_eval_results) / len(all_eval_results), 2) for k in dim_keys}
        dim_avgs["customer_intent"] = intent_score
        dim_avgs["deterministic_reliability"] = reliability_score
        total_score = round(sum(dim_avgs.values()), 2)

        print(f"=== LOCAL RUBRIC SCORE: {total_score} / 100.0 (across {len(all_eval_results)} outbound pairs + {len(reply_results)} reply cases + {len(rel_checks)} reliability checks) ===")
        for k, v in dim_avgs.items():
            print(f"  {k:28s}: {v:5.2f} / 10.00")

        # Lowest scoring outbound pairs
        scored_pairs = sorted(
            all_eval_results,
            key=lambda r: sum(r["scores"].values()),
        )
        print("\n=== LOWEST SCORING OUTBOUND CASES (top 15) ===")
        for r in scored_pairs[:15]:
            tot = round(sum(r["scores"].values()), 1)
            print(f"  [{r['suite']}] {r['test_id']} ({r['slug']}/{r['kind']}): {tot}/80 | notes={r['notes']}")

        print("\n=== FAILED REPLY CASES ===")
        for r in reply_results:
            if not r["ok"]:
                print(f"  {r['name']}: got={r['action']} expected={r['expected']} body={r['body']!r}")
        print(f"=== RELIABILITY CHECKS: {sum(rel_checks)}/{len(rel_checks)} -> {rel_checks} ===")
        return 0
    finally:
        for k, v in saved_keys.items():
            if v is not None:
                os.environ[k] = v


if __name__ == "__main__":
    raise SystemExit(main())
