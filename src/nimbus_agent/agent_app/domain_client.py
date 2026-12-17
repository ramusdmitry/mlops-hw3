"""Async HTTP client for the external NimbusDesk Domain API."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class DomainAPIError(Exception):
    status_code: int
    message: str
    retryable: bool = False
    lost_response: bool = False

    def __str__(self) -> str:
        return f"DomainAPIError({self.status_code}): {self.message}"


class DomainAPIClient:
    """Calls domain-api forwarding the caller's trusted bearer token and namespace."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 5.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    async def ping(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/health")
                return resp.status_code == 200
        except Exception:
            return False

    async def _request_read(
        self,
        path: str,
        bearer_token: str,
        namespace: str = "default",
        params: dict[str, Any] | None = None,
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "X-Namespace": namespace,
        }
        if fault_mode:
            headers["X-Fault-Mode"] = fault_mode

        last_err: DomainAPIError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.get(
                        f"{self.base_url}{path}",
                        headers=headers,
                        params=params,
                    )
                if resp.status_code >= 500:
                    last_err = DomainAPIError(
                        status_code=resp.status_code,
                        message=f"Domain API server error ({resp.status_code}): {resp.text[:200]}",
                        retryable=True,
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.25 * (2**attempt))
                        continue
                    raise last_err
                if resp.status_code >= 400:
                    detail = resp.text
                    try:
                        detail = resp.json().get("detail", detail)
                    except Exception:
                        pass
                    raise DomainAPIError(
                        status_code=resp.status_code,
                        message=str(detail),
                        retryable=False,
                    )
                return resp.json()
            except DomainAPIError:
                raise
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = DomainAPIError(
                    status_code=504 if isinstance(exc, httpx.TimeoutException) else 502,
                    message=f"Domain API transport error: {exc}",
                    retryable=True,
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                raise last_err from exc
        assert last_err is not None
        raise last_err

    async def get_account(
        self,
        bearer_token: str,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        return await self._request_read(
            "/v1/accounts/me",
            bearer_token=bearer_token,
            namespace=namespace,
            fault_mode=fault_mode,
        )

    async def get_service_status(
        self,
        service_id: str,
        bearer_token: str,
        region: str | None = None,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        params = {"region": region} if region else None
        return await self._request_read(
            f"/v1/service-status/{service_id}",
            bearer_token=bearer_token,
            namespace=namespace,
            params=params,
            fault_mode=fault_mode,
        )

    async def get_ticket(
        self,
        ticket_id: str,
        bearer_token: str,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        return await self._request_read(
            f"/v1/tickets/{ticket_id}",
            bearer_token=bearer_token,
            namespace=namespace,
            fault_mode=fault_mode,
        )

    async def create_ticket(
        self,
        bearer_token: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
        idempotency_key: str,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Idempotency-Key": idempotency_key,
            "X-Namespace": namespace,
            "Content-Type": "application/json",
        }
        if fault_mode:
            headers["X-Fault-Mode"] = fault_mode

        payload = {
            "service_id": service_id,
            "subject": subject,
            "description": description,
            "priority": priority,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/tickets",
                    headers=headers,
                    json=payload,
                )
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            raise DomainAPIError(
                status_code=502,
                message=(
                    f"Connection closed before receiving ticket creation response ({exc}). "
                    "The ticket may have been created; retry safely with the same Idempotency-Key."
                ),
                retryable=True,
                lost_response=True,
            ) from exc
        except httpx.TimeoutException as exc:
            raise DomainAPIError(
                status_code=504,
                message=f"Timeout waiting for ticket creation response: {exc}",
                retryable=True,
                lost_response=True,
            ) from exc
        except httpx.ConnectError as exc:
            raise DomainAPIError(
                status_code=502,
                message=f"Domain API unreachable: {exc}",
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            raise DomainAPIError(
                status_code=resp.status_code,
                message=str(detail),
                retryable=resp.status_code >= 500,
            )
        return resp.json()
