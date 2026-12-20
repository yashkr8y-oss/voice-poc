from typing import Any


async def lookup(query: str, idempotency_key: str) -> dict[str, Any]:
    return {
        "ok": True,
        "idempotency_key": idempotency_key,
        "lead": {"name": "Test Caller", "plan": "Starter", "status": "qualified"},
    }


async def book(slot_iso: str, lead_id: str, idempotency_key: str) -> dict[str, Any]:
    return {
        "ok": True,
        "idempotency_key": idempotency_key,
        "booking_id": f"bkg_{idempotency_key[:8]}",
        "slot_iso": slot_iso,
        "lead_id": lead_id,
    }


async def transfer(queue: str, reason: str, idempotency_key: str) -> dict[str, Any]:
    return {
        "ok": True,
        "idempotency_key": idempotency_key,
        "queue": queue,
        "reason": reason,
        "status": "queued",
    }
