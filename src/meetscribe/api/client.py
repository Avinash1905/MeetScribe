"""Python SDK client for MeetScribe API (HTTP and in-process modes)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from meetscribe.api.app import MeetScribeStore, health_payload
from meetscribe.api.routes_admin import list_audit_events, list_integrations
from meetscribe.api.routes_insights import (
    compute_speaker_stats,
    create_action_item,
    generate_summary,
    get_summary,
    list_action_items,
    search_meetings,
    update_action_item,
)
from meetscribe.api.routes_meetings import (
    create_meeting,
    delete_meeting,
    export_transcript,
    get_meeting,
    get_transcript,
    list_meetings,
    upload_audio,
)

try:
    import httpx

    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HAS_HTTPX = False


class MeetScribeClientError(RuntimeError):
    """Raised when an API call fails."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class MeetScribeClient:
    """Client for interacting with MeetScribe remotely or against a local store."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        store: Optional[MeetScribeStore] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.api_key = api_key
        self.timeout = timeout
        self.store = store if store is not None else (MeetScribeStore() if self.base_url is None else None)

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self.base_url:
            raise MeetScribeClientError("base_url is required for HTTP mode")
        url = f"{self.base_url}{path}"
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}

        if HAS_HTTPX:
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.request(method, url, params=clean_params, json=json_body, headers=self._headers())
                if resp.status_code >= 400:
                    raise MeetScribeClientError(resp.text, status_code=resp.status_code)
                return resp.json()
            except httpx.HTTPError as exc:
                raise MeetScribeClientError(str(exc)) from exc

        if clean_params:
            url = f"{url}?{urllib.parse.urlencode(clean_params)}"
        data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise MeetScribeClientError(detail, status_code=exc.code) from exc
        except urllib.error.URLError as exc:
            raise MeetScribeClientError(str(exc)) from exc

    def health(self) -> Dict[str, Any]:
        if self.store is not None:
            return health_payload()
        return self._request("GET", "/health")

    def list_meetings(self, tag: Optional[str] = None, limit: int = 50, offset: int = 0) -> Dict[str, Any]:
        if self.store is not None:
            return list_meetings(self.store, tag=tag, limit=limit, offset=offset)
        return self._request("GET", "/api/v1/meetings", params={"tag": tag, "limit": limit, "offset": offset})

    def create_meeting(
        self,
        title: str,
        participants: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        language: str = "en",
    ) -> Dict[str, Any]:
        payload = {"title": title, "participants": participants or [], "tags": tags or [], "language": language}
        if self.store is not None:
            return create_meeting(self.store, payload)
        return self._request("POST", "/api/v1/meetings", json_body=payload)

    def get_meeting(self, meeting_id: str) -> Dict[str, Any]:
        if self.store is not None:
            return get_meeting(self.store, meeting_id)
        return self._request("GET", f"/api/v1/meetings/{meeting_id}")

    def delete_meeting(self, meeting_id: str) -> Dict[str, Any]:
        if self.store is not None:
            return delete_meeting(self.store, meeting_id)
        return self._request("DELETE", f"/api/v1/meetings/{meeting_id}")

    def upload_audio(
        self,
        meeting_id: str,
        filename: str,
        *,
        content_type: str = "audio/wav",
        size_bytes: int = 0,
        duration_seconds: float = 0.0,
        transcript_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = {
            "filename": filename,
            "content_type": content_type,
            "size_bytes": size_bytes,
            "duration_seconds": duration_seconds,
            "transcript_text": transcript_text,
        }
        if self.store is not None:
            return upload_audio(self.store, meeting_id, payload)
        return self._request("POST", f"/api/v1/meetings/{meeting_id}/audio", json_body=payload)

    def get_transcript(self, meeting_id: str) -> Dict[str, Any]:
        if self.store is not None:
            return get_transcript(self.store, meeting_id)
        return self._request("GET", f"/api/v1/meetings/{meeting_id}/transcript")

    def export_transcript(self, meeting_id: str, fmt: str = "vtt") -> Dict[str, Any]:
        if self.store is not None:
            return export_transcript(self.store, meeting_id, fmt=fmt)
        return self._request("GET", f"/api/v1/meetings/{meeting_id}/export", params={"format": fmt})

    def get_summary(self, meeting_id: str, regenerate: bool = False) -> Dict[str, Any]:
        if self.store is not None:
            return generate_summary(self.store, meeting_id) if regenerate else get_summary(self.store, meeting_id)
        method = "POST" if regenerate else "GET"
        return self._request(method, f"/api/v1/meetings/{meeting_id}/summary")

    def get_speaker_stats(self, meeting_id: str) -> Dict[str, Any]:
        if self.store is not None:
            return compute_speaker_stats(self.store, meeting_id)
        return self._request("GET", f"/api/v1/meetings/{meeting_id}/speakers")

    def list_action_items(self, meeting_id: Optional[str] = None, status: Optional[str] = None) -> Dict[str, Any]:
        if self.store is not None:
            return list_action_items(self.store, meeting_id=meeting_id, status=status)
        return self._request("GET", "/api/v1/actions", params={"meeting_id": meeting_id, "status": status})

    def create_action_item(
        self,
        meeting_id: str,
        title: str,
        owner: str = "unassigned",
        priority: str = "medium",
        due_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = {"meeting_id": meeting_id, "title": title, "owner": owner, "priority": priority, "due_date": due_date}
        if self.store is not None:
            return create_action_item(self.store, payload)
        return self._request("POST", "/api/v1/actions", json_body=payload)

    def update_action_item(self, item_id: str, **updates: Any) -> Dict[str, Any]:
        if self.store is not None:
            return update_action_item(self.store, item_id, updates)
        return self._request("PATCH", f"/api/v1/actions/{item_id}", json_body=updates)

    def search(self, query: str, limit: int = 10, meeting_id: Optional[str] = None) -> Dict[str, Any]:
        payload = {"query": query, "limit": limit, "meeting_id": meeting_id}
        if self.store is not None:
            return search_meetings(self.store, payload)
        return self._request("POST", "/api/v1/search", json_body=payload)

    def list_audit_events(self, limit: int = 100) -> Dict[str, Any]:
        if self.store is not None:
            return list_audit_events(self.store, limit=limit)
        return self._request("GET", "/api/v1/admin/audit", params={"limit": limit})

    def list_integrations(self) -> Dict[str, Any]:
        if self.store is not None:
            return list_integrations(self.store)
        return self._request("GET", "/api/v1/admin/integrations")
