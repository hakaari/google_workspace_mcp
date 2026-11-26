"""Fork addition: read gates for Gmail and Calendar.

WORKSPACE_MCP_GMAIL_ALLOWED_LABEL
    One user label ID (``Label_<digits>``). Only messages carrying it are
    visible: searches are restricted to it, any other message reads as not
    found, and a thread keeps only its labelled messages.
WORKSPACE_MCP_CALENDAR_ALLOWED_IDS
    Comma-separated calendar IDs (``primary`` or an ID such as
    ``name@group.calendar.google.com``). Only these calendars are listed and
    readable, and only regular events (event type ``default``) are returned.
    Private and confidential events become a time-only "Busy" entry, or are
    dropped when the request searches event content.

Unset means upstream behaviour. When set, every request the Gmail or Calendar
client builds, batch members included, is a :class:`GatedRequest`
(googleapiclient's ``requestBuilder`` hook): API methods outside the gate's
list are refused before anything is sent, and responses are filtered before
any tool sees them.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import httplib2
from fastmcp.exceptions import ToolError
from googleapiclient.errors import HttpError
from googleapiclient.http import HttpRequest
from googleapiclient.model import JsonModel

logger = logging.getLogger(__name__)

GMAIL_LABEL_ENV = "WORKSPACE_MCP_GMAIL_ALLOWED_LABEL"
CALENDAR_IDS_ENV = "WORKSPACE_MCP_CALENDAR_ALLOWED_IDS"

_USER_LABEL_ID = re.compile(r"Label_[0-9]+")
_CALENDAR_ID = re.compile(r"primary|[^@\s,]+@[^@\s,]+")

# Gmail's own answer for a missing entity, so a hidden message or event is
# indistinguishable from one that does not exist.
_NOT_FOUND_BODY = json.dumps(
    {
        "error": {
            "code": 404,
            "message": "Requested entity was not found.",
            "errors": [
                {
                    "message": "Requested entity was not found.",
                    "domain": "global",
                    "reason": "notFound",
                }
            ],
            "status": "NOT_FOUND",
        }
    }
).encode()


class GateDenied(ToolError):
    """A request the read gate refuses outright; nothing was sent to Google."""


@dataclass(frozen=True)
class GateConfig:
    gmail_label: str | None
    calendar_ids: frozenset[str] | None


def _parse_gmail_label(raw: str) -> str:
    label = raw.strip()
    if not label:
        raise ValueError(
            f"{GMAIL_LABEL_ENV} is set but empty; unset it to expose all mail"
        )
    if not _USER_LABEL_ID.fullmatch(label):
        raise ValueError(
            f"{GMAIL_LABEL_ENV} ({label!r}) is not a user label ID: expected "
            "Label_<digits>; label names and system labels such as INBOX are "
            "not accepted"
        )
    return label


def _parse_calendar_ids(raw: str) -> frozenset[str]:
    if not raw.strip():
        raise ValueError(
            f"{CALENDAR_IDS_ENV} is set but empty; unset it to expose all calendars"
        )
    ids = set()
    for position, entry in enumerate(raw.split(","), start=1):
        entry = entry.strip()
        if not entry:
            raise ValueError(
                f"{CALENDAR_IDS_ENV}: entry {position} is empty (stray comma?)"
            )
        if not _CALENDAR_ID.fullmatch(entry):
            raise ValueError(
                f"{CALENDAR_IDS_ENV}: entry {position} ({entry!r}) is not a "
                "calendar ID: expected primary or an ID such as "
                "name@group.calendar.google.com; calendar names are not accepted"
            )
        ids.add(entry)
    return frozenset(ids)


@functools.cache
def load_config() -> GateConfig:
    """Read both gates from the environment; raises ValueError on a bad value."""
    label = os.environ.get(GMAIL_LABEL_ENV)
    calendars = os.environ.get(CALENDAR_IDS_ENV)
    return GateConfig(
        gmail_label=None if label is None else _parse_gmail_label(label),
        calendar_ids=None if calendars is None else _parse_calendar_ids(calendars),
    )


def describe_active_gates() -> list[str]:
    """One line per active gate, for the startup log."""
    config = load_config()
    active = []
    if config.gmail_label is not None:
        active.append(f"Gmail limited to label {config.gmail_label}")
    if config.calendar_ids is not None:
        active.append(f"Calendar limited to {len(config.calendar_ids)} calendar(s)")
    return active


def gated_build_kwargs(service_name: str) -> dict[str, Any]:
    """Extra ``build()`` arguments for a service: none unless its gate is set."""
    config = load_config()
    if service_name == "gmail" and config.gmail_label is not None:
        policy: _GmailPolicy | _CalendarPolicy = _GmailPolicy(config.gmail_label)
    elif service_name == "calendar" and config.calendar_ids is not None:
        policy = _CalendarPolicy(config.calendar_ids)
    else:
        return {}
    return {"requestBuilder": functools.partial(GatedRequest, policy=policy)}


class GatedRequest(HttpRequest):
    """An HttpRequest the policy has admitted, whose response it filters.

    Batch requests serialise ``uri`` and run ``postproc`` on each member's
    response, so they pass through the same checks as ``execute()``.
    """

    def __init__(self, http, postproc, uri, *, policy, **kwargs):
        uri, response_filter = policy.admit(kwargs.get("methodId"), uri, http)
        super().__init__(
            http,
            lambda resp, content: response_filter(postproc(resp, content)),
            uri,
            **kwargs,
        )


def _denied(message: str) -> GateDenied:
    logger.warning("[read_gate] refused: %s", message)
    return GateDenied(f"access denied: {message}")


def _not_found(uri: str) -> HttpError:
    return HttpError(
        httplib2.Response({"status": "404", "reason": "Not Found"}),
        _NOT_FOUND_BODY,
        uri=uri,
    )


def _unchanged(data: Any) -> Any:
    return data


def _path_after(uri: str, segment: str) -> list[str]:
    """The unquoted path segments that follow ``segment`` in ``uri``."""
    segments = urlsplit(uri).path.split("/")
    if segment not in segments:
        return []
    return [unquote(s) for s in segments[segments.index(segment) + 1 :]]


def _query_pairs(uri: str) -> list[tuple[str, str]]:
    return parse_qsl(urlsplit(uri).query, keep_blank_values=True)


def _replace_query(uri: str, pairs: list[tuple[str, str]]) -> str:
    return urlunsplit(urlsplit(uri)._replace(query=urlencode(pairs)))


class _GmailPolicy:
    def __init__(self, label: str):
        self.label = label
        # Messages this tool call has already seen carrying the label.
        self._labelled: set[str] = set()

    def admit(self, method_id, uri, http):
        path = _path_after(uri, "users")
        if path[:1] != ["me"]:
            raise _denied(f"{method_id} for a mailbox other than 'me'")
        if method_id == "gmail.users.messages.list":
            # An API parameter, ANDed with the query by Gmail: nothing in the
            # query text can widen it.
            return _replace_query(
                uri, _query_pairs(uri) + [("labelIds", self.label)]
            ), _unchanged
        if method_id == "gmail.users.messages.get":
            return _with_label_ids_field(uri), functools.partial(self._message, uri)
        if method_id == "gmail.users.threads.get":
            return uri, functools.partial(self._thread, uri)
        if method_id == "gmail.users.messages.attachments.get":
            # path: me / messages / {messageId} / attachments / {id}
            return uri, functools.partial(self._attachment, uri, http, path[2])
        raise _denied(f"{method_id} is not available while {GMAIL_LABEL_ENV} is set")

    def _carries_label(self, message: dict) -> bool:
        return self.label in (message.get("labelIds") or [])

    def _message(self, uri: str, data: dict) -> dict:
        if not self._carries_label(data):
            raise _not_found(uri)
        self._labelled.add(data.get("id"))
        return data

    def _thread(self, uri: str, data: dict) -> dict:
        messages = [m for m in data.get("messages") or [] if self._carries_label(m)]
        if not messages:
            raise _not_found(uri)
        self._labelled.update(m.get("id") for m in messages)
        # A thread's snippet comes from its latest message, labelled or not.
        thread = {key: value for key, value in data.items() if key != "snippet"}
        return {**thread, "messages": messages}

    def _attachment(self, uri: str, http, message_id: str, data: dict) -> dict:
        if message_id not in self._labelled:
            labels = HttpRequest(
                http,
                JsonModel(data_wrapper=False).response,
                _message_labels_uri(uri),
                methodId="gmail.users.messages.get",
            ).execute()
            if not self._carries_label(labels):
                raise _not_found(uri)
            self._labelled.add(message_id)
        return data


def _with_label_ids_field(uri: str) -> str:
    """Make sure a partial (``fields=``) response still carries ``labelIds``."""
    pairs = _query_pairs(uri)
    if not any(key == "fields" for key, _ in pairs):
        return uri
    return _replace_query(
        uri,
        [
            (key, f"{value},labelIds")
            if key == "fields" and "labelIds" not in value.split(",")
            else (key, value)
            for key, value in pairs
        ],
    )


def _message_labels_uri(attachment_uri: str) -> str:
    """messages.get for the attachment's message, returning only its labels."""
    parts = urlsplit(attachment_uri)
    return urlunsplit(
        parts._replace(
            path=parts.path.split("/attachments/")[0],
            query=urlencode({"format": "minimal", "fields": "labelIds", "alt": "json"}),
        )
    )


# Fields a private event keeps: when it is, never what it is.
_BUSY_FIELDS = (
    "kind",
    "id",
    "status",
    "start",
    "end",
    "endTimeUnspecified",
    "originalStartTime",
    "recurringEventId",
    "recurrence",
    "transparency",
)
# events.list parameters that match on event content. A "Busy" hit for one of
# them would reveal what a private event contains, so private events are
# dropped instead.
_CONTENT_FILTERS = {"q", "privateExtendedProperty", "sharedExtendedProperty", "iCalUID"}


class _CalendarPolicy:
    def __init__(self, calendar_ids: frozenset[str]):
        self.calendar_ids = calendar_ids

    def admit(self, method_id, uri, http):
        if method_id == "calendar.calendarList.list":
            return uri, self._calendar_list
        if method_id in ("calendar.events.list", "calendar.events.get"):
            path = _path_after(uri, "calendars")
            calendar_id = path[0] if path else ""
            if calendar_id not in self.calendar_ids:
                raise _denied(f"calendar {calendar_id!r} is not in {CALENDAR_IDS_ENV}")
            if method_id == "calendar.events.get":
                return uri, functools.partial(self._event, uri)
            searching = any(key in _CONTENT_FILTERS for key, _ in _query_pairs(uri))
            return uri, functools.partial(self._events, searching)
        raise _denied(f"{method_id} is not available while {CALENDAR_IDS_ENV} is set")

    def _calendar_list(self, data: dict) -> dict:
        items = [
            calendar
            for calendar in data.get("items") or []
            if calendar.get("id") in self.calendar_ids
            or (calendar.get("primary") and "primary" in self.calendar_ids)
        ]
        return {**data, "items": items}

    def _event(self, uri: str, data: dict) -> dict:
        event = _visible_event(data, searching=False)
        if event is None:
            raise _not_found(uri)
        return event

    def _events(self, searching: bool, data: dict) -> dict:
        items = []
        for event in data.get("items") or []:
            visible = _visible_event(event, searching)
            if visible is not None:
                items.append(visible)
        return {**data, "items": items}


def _visible_event(event: dict, searching: bool) -> dict | None:
    """The event as the gate shows it, or None when it is hidden."""
    if event.get("eventType", "default") != "default":
        return None
    if event.get("visibility") in ("private", "confidential"):
        if searching:
            return None
        busy = {key: event[key] for key in _BUSY_FIELDS if key in event}
        return {**busy, "summary": "Busy", "visibility": "private"}
    return event
