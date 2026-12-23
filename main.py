import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.logger import logger
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from conversation_guard import ConversationGuard
from llm_composer import LLMComposer
from schemas import ContextPush, PAYLOAD_MODELS, ReplyRequest, Scope, TickRequest
from state_store import conversation_store, parse_iso_datetime, store
from validator import ResponseValidator


START_TIME = time.monotonic()
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _load_local_dotenv() -> None:
    """Populate unset environment variables from .env without overriding runtime env or logging secrets."""
    if os.getenv("VERA_SKIP_DOTENV", "").strip() in {"1", "true", "yes"}:
        return
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        k = key.strip()
        v = val.strip().strip('"').strip("'")
        if k and v:
            os.environ.setdefault(k, v)


_load_local_dotenv()


app = FastAPI(title="magicpin AI Challenge Bot", version=os.getenv("APP_VERSION", "1.0.0"))
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
composer = LLMComposer()
response_validator = ResponseValidator()
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_team_members(value: str) -> list[str]:
    members = [member.strip() for member in value.split(",") if member.strip()]
    return members or ["Ayush Bhardwaj"]


def _is_opted_out(merchant: dict[str, Any], customer: dict[str, Any] | None) -> bool:
    if merchant.get("opted_out") is True:
        return True
    sub_status = str((merchant.get("subscription") or {}).get("status") or "").lower()
    if sub_status in {"opted_out", "do_not_contact", "unsubscribed"}:
        return True
    signals = {str(s).lower() for s in (merchant.get("signals") or [])}
    if "opted_out" in signals or "do_not_contact" in signals or "unsubscribed" in signals:
        return True
    if customer:
        if customer.get("opted_out") is True:
            return True
        cust_signals = {str(s).lower() for s in (customer.get("signals") or [])}
        if "opted_out" in cust_signals or "do_not_contact" in cust_signals or "unsubscribed" in cust_signals:
            return True
        prefs = customer.get("preferences") or {}
        if prefs.get("reminder_opt_in") is False or prefs.get("marketing_opt_in") is False:
            return True
        if str(customer.get("state") or "").lower() in {"opted_out", "unsubscribed", "do_not_contact"}:
            return True
        consent = customer.get("consent")
        if isinstance(consent, dict):
            if consent.get("opted_out") is True:
                return True
            if str(consent.get("status") or "").lower() in {"revoked", "opted_out", "unsubscribed"}:
                return True
    return False


def _trigger_sort_key(trigger: dict[str, Any]) -> tuple[int, float]:
    urgency = int(trigger.get("urgency") or 0)
    exp_dt = parse_iso_datetime(trigger.get("expires_at"))
    exp_ts = exp_dt.timestamp() if exp_dt is not None else float("inf")
    return (-urgency, exp_ts)


@app.get("/")
async def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.head("/")
async def serve_ui_head() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    logger.warning("Validation failed on %s: %s", request.url.path, exc.errors())
    body: dict[str, Any]
    if request.url.path == "/v1/context":
        body = {"accepted": False, "reason": "validation_error", "details": exc.errors()}
    else:
        body = {"error": "validation_error", "details": exc.errors()}
    return JSONResponse(status_code=400, content=body)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "details": "unexpected server error"},
    )


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": int(time.monotonic() - START_TIME),
        "contexts_loaded": await store.counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    runtime_model = os.getenv("MODEL_NAME") or f"{composer.model} via {composer.provider}"
    return {
        "team_name": os.getenv("TEAM_NAME", "Ayush Bhardwaj"),
        "team_members": parse_team_members(os.getenv("TEAM_MEMBERS", "Ayush Bhardwaj")),
        "model": runtime_model,
        "approach": "Gemini-backed grounded hybrid + category-aware deterministic context router",
        "contact_email": os.getenv("CONTACT_EMAIL", "2023kuec2048@iiitkota.ac.in"),
        "version": os.getenv("APP_VERSION", "1.0.0"),
        "submitted_at": os.getenv("SUBMITTED_AT", "2026-04-26T08:00:00Z"),
    }


@app.post("/v1/context")
async def push_context(body: ContextPush) -> JSONResponse:
    try:
        scope = Scope(body.scope)
    except ValueError:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of: {', '.join(scope.value for scope in Scope)}",
            },
        )

    payload_model = PAYLOAD_MODELS[scope]
    try:
        validated_payload = payload_model.model_validate(body.payload).model_dump(
            mode="json", by_alias=True
        )
    except ValidationError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_payload",
                "details": exc.errors(),
            },
        )
    accepted, current_version = await store.put_if_newer(
        scope, body.context_id, body.version, validated_payload
    )

    if not accepted:
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": "stale_version",
                "current_version": current_version,
            },
        )

    logger.info("Stored %s %s v%s", scope.value, body.context_id, body.version)
    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": utc_now_iso(),
        },
    )


@app.post("/v1/tick")
async def tick(body: TickRequest) -> dict[str, list[Any]]:
    now_dt = parse_iso_datetime(body.now) or datetime.now(UTC)

    # Resolve triggers first so we can prioritize by urgency & nearest expiry
    resolved_items: list[tuple[str, dict[str, Any]]] = []
    for trigger_id in body.available_triggers:
        trigger = await store.get_payload(Scope.trigger, trigger_id)
        if trigger:
            resolved_items.append((trigger_id, trigger))
    resolved_items.sort(key=lambda item: _trigger_sort_key(item[1]))

    actions: list[dict[str, Any]] = []
    for trigger_id, trigger in resolved_items[:20]:
        if trigger.get("opted_out") is True or (trigger.get("payload") or {}).get("opted_out") is True:
            continue
        exp_dt = parse_iso_datetime(trigger.get("expires_at"))
        if exp_dt is not None and exp_dt <= now_dt:
            continue

        wait_dt = parse_iso_datetime(trigger.get("wait_until"))
        if wait_dt is not None and now_dt < wait_dt:
            continue

        supp_key = str(trigger.get("suppression_key") or "")
        if supp_key and supp_key in store.sent_suppression_keys:
            continue

        merchant_id = trigger.get("merchant_id")
        if not merchant_id:
            continue

        merchant = await store.get_payload(Scope.merchant, merchant_id)
        if not merchant:
            continue

        category_slug = merchant.get("category_slug")
        if not category_slug:
            continue

        category = await store.get_payload(Scope.category, category_slug)
        if not category:
            continue

        customer_id = trigger.get("customer_id")
        customer = None
        if customer_id:
            customer = await store.get_payload(Scope.customer, customer_id)
            if not customer:
                continue

        if _is_opted_out(merchant, customer):
            continue

        if await store.is_in_cooldown(merchant_id, customer_id, now_dt):
            continue

        try:
            action = await composer.generate_action(
                category, merchant, trigger, customer, conversation_history=[], now=now_dt
            )
        except Exception as exc:
            logger.warning("LLM composer failed for trigger %s: %s", trigger_id, exc)
            continue

        recipient_name = (
            ((customer or {}).get("identity") or {}).get("name")
            or ((merchant or {}).get("identity") or {}).get("owner_first_name")
            or ((merchant or {}).get("identity") or {}).get("name")
            or "Partner"
        )
        business_name = ((merchant or {}).get("identity") or {}).get("name") or str(merchant_id)
        kind_slug = str(trigger.get("kind") or "update")
        prefix = "merchant" if customer_id else "vera"
        action.update(
            {
                "conversation_id": f"conv_{merchant_id}_{trigger_id}_{int(time.time() * 1000)}",
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": "merchant_on_behalf" if customer_id else "vera",
                "trigger_id": trigger_id,
                "template_name": f"{prefix}_{kind_slug}_v1",
                "template_params": [str(recipient_name), str(business_name), kind_slug.replace("_", " ")],
                "suppression_key": supp_key,
            }
        )
        action = response_validator.normalize_action(action)
        if not await store.reserve_suppression_key(str(action.get("suppression_key") or "")):
            continue
        actions.append(action)
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    now_dt = parse_iso_datetime(body.received_at) or datetime.now(UTC)
    meta = await conversation_store.get_meta(body.conversation_id)
    if meta.get("ended"):
        return {
            "action": "end",
            "rationale": "Conversation was already ended after opt-out or terminal status.",
        }

    history = await conversation_store.append_turn(
        body.conversation_id, body.from_role, body.message, body.turn_number
    )
    merchant = await store.get_payload(Scope.merchant, body.merchant_id) if body.merchant_id else None
    customer = await store.get_payload(Scope.customer, body.customer_id) if body.customer_id else None
    guard = ConversationGuard(
        body.conversation_id,
        body.merchant_id,
        body.message,
        history,
        merchant=merchant,
        customer=customer,
        from_role=body.from_role,
    )
    response = guard.route()
    is_opt_out = bool(response.pop("opt_out", False))
    if guard.intent_actioned:
        await conversation_store.append_flag(body.conversation_id, {"intent_actioned": True})

    if response.get("action") == "end":
        await conversation_store.set_meta(body.conversation_id, ended=True)
        if is_opt_out:
            await store.set_cooldown(body.merchant_id, body.customer_id, now_dt + timedelta(days=365))
        return response

    if response.get("action") == "wait":
        wait_secs = int(response.get("wait_seconds") or 14400)
        await store.set_cooldown(body.merchant_id, body.customer_id, now_dt + timedelta(seconds=wait_secs))
        return response

    async def _finalize_reply_send(res: dict[str, Any]) -> dict[str, Any]:
        normalized = response_validator.normalize_action(res)
        if normalized.get("action") == "send":
            last_body = str(meta.get("last_bot_body") or "").strip()
            curr_body = str(normalized.get("body") or "").strip()
            if last_body and curr_body and curr_body == last_body:
                alt = (
                    "Checking back on the note above — share the timing or edit you'd like and I'll update it right away."
                    if body.from_role == "customer"
                    else "Checking back on that draft — reply SEND to proceed or tell me any change you'd like."
                )
                normalized["body"] = response_validator.clamp_body(alt)
            await conversation_store.set_meta(body.conversation_id, last_bot_body=normalized.get("body", ""))
        return normalized

    if response.get("body") != "[LLM COMPOSE STUB]":
        return await _finalize_reply_send(response)

    if not body.merchant_id or not merchant:
        return {
            "action": "wait",
            "wait_seconds": 300,
            "rationale": "Waiting for merchant context before composing reply.",
        }

    category_slug = merchant.get("category_slug") or ""
    category = (await store.get_payload(Scope.category, category_slug)) if category_slug else None
    if not category:
        category = {"slug": category_slug}

    try:
        action = await composer.generate_action(
            category, merchant, {}, customer, history, now=now_dt, mode="reply"
        )
        return await _finalize_reply_send(action)
    except Exception as exc:
        logger.warning("LLM composer failed for reply %s: %s", body.conversation_id, exc)
        return {
            "action": "wait",
            "wait_seconds": 300,
            "rationale": "Temporary composer fallback wait.",
        }


@app.post("/v1/teardown")
async def teardown_state() -> dict[str, str]:
    await store.teardown()
    return {"status": "success", "message": "State cleared"}
