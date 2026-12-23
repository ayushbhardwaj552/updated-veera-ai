import asyncio
from datetime import datetime, timezone
from typing import Any, Optional

from schemas import Scope


contexts: dict[tuple[str, str], dict] = {}
conversations: dict[str, list[dict]] = {}
conversation_meta: dict[str, dict[str, Any]] = {}
merchant_auto_replies: dict[str, dict] = {}
sent_suppression_keys: set[str] = set()
cooldowns: dict[str, datetime] = {}


def parse_iso_datetime(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 string or datetime into a UTC-aware datetime."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


class AsyncContextStore:
    def __init__(self, backing_store: dict[tuple[str, str], dict]) -> None:
        self._store = backing_store
        self._lock = asyncio.Lock()
        self.sent_suppression_keys = sent_suppression_keys

    async def put_if_newer(
        self, scope: Scope, context_id: str, version: int, payload: dict[str, Any]
    ) -> tuple[bool, Optional[int]]:
        key = (scope.value, context_id)
        async with self._lock:
            current = self._store.get(key)
            if current is not None:
                cur_ver = int(current["version"])
                if version < cur_ver:
                    return False, cur_ver
                if version == cur_ver:
                    # Per spec §2.1: re-posting the same version is an idempotent no-op
                    return True, cur_ver
            self._store[key] = {"version": version, "payload": payload}
            return True, None

    async def counts(self) -> dict[str, int]:
        counts = {scope.value: 0 for scope in Scope}
        async with self._lock:
            for scope, _ in self._store:
                if scope in counts:
                    counts[scope] += 1
        return counts

    async def get_payload(self, scope: Scope | str, context_id: str) -> dict | None:
        scope_value = scope.value if isinstance(scope, Scope) else scope
        async with self._lock:
            current = self._store.get((scope_value, context_id))
            if current is not None:
                return dict(current["payload"])
            # Fallback lookup by canonical payload identifier when context_id != slug/id
            if scope_value == Scope.category.value:
                for (stored_scope, _), entry in self._store.items():
                    if stored_scope == scope_value and entry["payload"].get("slug") == context_id:
                        return dict(entry["payload"])
            elif scope_value == Scope.trigger.value:
                for (stored_scope, _), entry in self._store.items():
                    if stored_scope == scope_value and entry["payload"].get("id") == context_id:
                        return dict(entry["payload"])
            return None

    async def latest_payload_for_scope(self, scope: Scope | str) -> dict | None:
        scope_value = scope.value if isinstance(scope, Scope) else scope
        async with self._lock:
            latest: dict | None = None
            latest_version = -1
            for (stored_scope, _), value in self._store.items():
                if stored_scope != scope_value:
                    continue
                version = int(value.get("version", -1))
                if version > latest_version:
                    latest = dict(value["payload"])
                    latest_version = version
            return latest

    async def reserve_suppression_key(self, suppression_key: str) -> bool:
        if not suppression_key:
            return True
        async with self._lock:
            if suppression_key in self.sent_suppression_keys:
                return False
            self.sent_suppression_keys.add(suppression_key)
            return True

    async def set_cooldown(
        self,
        merchant_id: Optional[str],
        customer_id: Optional[str],
        until_dt: datetime,
    ) -> None:
        if not merchant_id and not customer_id:
            return
        until_utc = until_dt if until_dt.tzinfo is not None else until_dt.replace(tzinfo=timezone.utc)
        async with self._lock:
            if customer_id:
                cooldowns[f"customer:{customer_id}"] = until_utc
            elif merchant_id:
                cooldowns[f"merchant:{merchant_id}"] = until_utc

    async def is_in_cooldown(
        self,
        merchant_id: Optional[str],
        customer_id: Optional[str],
        now_dt: datetime,
    ) -> bool:
        now_utc = now_dt if now_dt.tzinfo is not None else now_dt.replace(tzinfo=timezone.utc)
        async with self._lock:
            keys = []
            if customer_id:
                keys.append(f"customer:{customer_id}")
            if merchant_id:
                keys.append(f"merchant:{merchant_id}")
            for key in keys:
                until = cooldowns.get(key)
                if until is not None and now_utc < until:
                    return True
            return False

    async def teardown(self) -> None:
        async with self._lock:
            self._store.clear()
            self.sent_suppression_keys.clear()
            merchant_auto_replies.clear()
            conversations.clear()
            conversation_meta.clear()
            cooldowns.clear()


class ConversationStore:
    def __init__(self, backing_store: dict[str, list[dict]]) -> None:
        self._store = backing_store
        self._lock = asyncio.Lock()

    async def append_turn(
        self, conversation_id: str, from_role: str, message: str, turn_number: int
    ) -> list[dict]:
        turn = {"from": from_role, "msg": message, "turn": turn_number}
        async with self._lock:
            history = self._store.setdefault(conversation_id, [])
            # Idempotent deduplication for retried identical turns
            for existing in reversed(history):
                if (
                    existing.get("turn") == turn_number
                    and existing.get("from") == from_role
                    and existing.get("msg") == message
                ):
                    return list(history)
            history.append(turn)
            return list(history)

    async def append_flag(self, conversation_id: str, flag: dict[str, Any]) -> None:
        async with self._lock:
            self._store.setdefault(conversation_id, []).append(flag)

    async def set_meta(self, conversation_id: str, **updates: Any) -> None:
        async with self._lock:
            meta = conversation_meta.setdefault(conversation_id, {})
            meta.update(updates)

    async def get_meta(self, conversation_id: str) -> dict[str, Any]:
        async with self._lock:
            return dict(conversation_meta.get(conversation_id, {}))

    async def history(self, conversation_id: str) -> list[dict]:
        async with self._lock:
            return list(self._store.get(conversation_id, []))


store = AsyncContextStore(contexts)
conversation_store = ConversationStore(conversations)
