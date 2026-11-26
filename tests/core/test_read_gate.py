"""Fork addition: Gmail label gate and Calendar gate (core/read_gate.py).

Services are built by the real build_google_service from the bundled discovery
documents, so requests go through googleapiclient exactly as in production;
only the HTTP transport is a recorded mock.
"""

import base64
import json

import pytest
from google.auth.credentials import AnonymousCredentials
from googleapiclient.errors import HttpError
from googleapiclient.http import HttpMockSequence, HttpRequest

import auth.google_auth as google_auth
from core import read_gate
from core.read_gate import CALENDAR_IDS_ENV, GMAIL_LABEL_ENV, GateDenied
from gcalendar.calendar_tools import get_events, list_calendars
from gmail.gmail_tools import (
    get_gmail_attachment_content,
    get_gmail_message_content,
    get_gmail_thread_content,
    list_gmail_labels,
    search_gmail_messages,
)

LABEL = "Label_42"
USER = "user@example.com"
TEAM = "team@group.calendar.google.com"


@pytest.fixture(autouse=True)
def _no_gates(monkeypatch):
    monkeypatch.delenv(GMAIL_LABEL_ENV, raising=False)
    monkeypatch.delenv(CALENDAR_IDS_ENV, raising=False)
    read_gate.load_config.cache_clear()
    yield
    read_gate.load_config.cache_clear()


def _gates(monkeypatch, label=None, calendars=None):
    if label is not None:
        monkeypatch.setenv(GMAIL_LABEL_ENV, label)
    if calendars is not None:
        monkeypatch.setenv(CALENDAR_IDS_ENV, calendars)
    read_gate.load_config.cache_clear()


def _ok(body):
    return ({"status": "200"}, json.dumps(body))


def _service(monkeypatch, name, *responses):
    http = HttpMockSequence(list(responses))
    monkeypatch.setattr(google_auth, "_build_authorized_http", lambda _creds: http)
    version = {"gmail": "v1", "calendar": "v3"}[name]
    return google_auth.build_google_service(name, version, AnonymousCredentials()), http


def _unwrap(tool):
    fn = tool.fn if hasattr(tool, "fn") else tool
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _b64(text):
    return base64.urlsafe_b64encode(text.encode()).decode()


def _message(message_id, subject, labels, body="body"):
    return {
        "id": message_id,
        "threadId": "t1",
        "labelIds": labels,
        "snippet": subject,
        "payload": {
            "mimeType": "text/plain",
            "headers": [
                {"name": "Subject", "value": subject},
                {"name": "From", "value": "alice@example.com"},
            ],
            "body": {"data": _b64(body), "size": len(body)},
        },
    }


# --- configuration ---------------------------------------------------------


def test_unset_keeps_upstream_build():
    assert read_gate.gated_build_kwargs("gmail") == {}
    assert read_gate.gated_build_kwargs("calendar") == {}
    assert read_gate.describe_active_gates() == []


def test_unset_sends_requests_unchanged(monkeypatch):
    service, http = _service(monkeypatch, "gmail", _ok(_message("m2", "x", ["INBOX"])))
    request = service.users().messages().get(userId="me", id="m2")
    assert type(request) is HttpRequest
    assert request.execute()["id"] == "m2"


def test_valid_values_activate_only_their_service(monkeypatch):
    _gates(monkeypatch, label=" Label_42 ", calendars=f"primary, {TEAM}")
    config = read_gate.load_config()
    assert config.gmail_label == LABEL
    assert config.calendar_ids == {"primary", TEAM}
    assert read_gate.gated_build_kwargs("drive") == {}
    assert set(read_gate.gated_build_kwargs("gmail")) == {"requestBuilder"}
    assert set(read_gate.gated_build_kwargs("calendar")) == {"requestBuilder"}
    assert read_gate.describe_active_gates() == [
        "Gmail limited to label Label_42",
        "Calendar limited to 2 calendar(s)",
    ]


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ("", "set but empty"),
        ("  ", "set but empty"),
        ("INBOX", "not a user label ID"),
        ("CATEGORY_PERSONAL", "not a user label ID"),
        ("mcp", "not a user label ID"),
        ("Label_", "not a user label ID"),
        ("Label_1,Label_2", "not a user label ID"),
    ],
)
def test_malformed_label_is_rejected(monkeypatch, label, message):
    _gates(monkeypatch, label=label)
    with pytest.raises(ValueError, match=message):
        read_gate.load_config()


@pytest.mark.parametrize(
    ("calendars", "message"),
    [
        ("", "set but empty"),
        (f"{TEAM},", "entry 2 is empty"),
        (f",{TEAM}", "entry 1 is empty"),
        ("Team calendar", "not a calendar ID"),
        ("team", "not a calendar ID"),
        ("a@b@c", "not a calendar ID"),
    ],
)
def test_malformed_calendar_ids_are_rejected(monkeypatch, calendars, message):
    _gates(monkeypatch, calendars=calendars)
    with pytest.raises(ValueError, match=message):
        read_gate.load_config()


def test_malformed_value_fails_every_service_build(monkeypatch):
    _gates(monkeypatch, label="INBOX")
    with pytest.raises(ValueError):
        _service(monkeypatch, "gmail")


# --- Gmail -----------------------------------------------------------------


def test_search_is_restricted_by_label_parameter(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, http = _service(monkeypatch, "gmail", _ok({"messages": []}))
    query = "from:boss) OR (in:anywhere -label:x"
    service.users().messages().list(userId="me", q=query).execute()
    uri = http.request_sequence[0][0]
    assert f"labelIds={LABEL}" in uri
    assert "q=from%3Aboss%29+OR+%28in%3Aanywhere+-label%3Ax" in uri


def test_message_without_label_reads_as_not_found(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, _ = _service(
        monkeypatch,
        "gmail",
        _ok(_message("m1", "shown", [LABEL, "INBOX"])),
        _ok(_message("m2", "hidden", ["INBOX"])),
    )
    shown = service.users().messages().get(userId="me", id="m1").execute()
    assert shown["id"] == "m1"
    with pytest.raises(HttpError) as excinfo:
        service.users().messages().get(userId="me", id="m2").execute()
    assert excinfo.value.resp.status == 404
    assert "hidden" not in str(excinfo.value)


def test_partial_message_response_still_requests_labels(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, http = _service(
        monkeypatch, "gmail", _ok({"id": "m1", "labelIds": [LABEL]})
    )
    service.users().messages().get(
        userId="me", id="m1", fields="id,payload(parts)"
    ).execute()
    assert "fields=id%2Cpayload%28parts%29%2ClabelIds" in http.request_sequence[0][0]


def test_message_without_label_ids_in_response_is_hidden(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, _ = _service(monkeypatch, "gmail", _ok({"id": "m1"}))
    with pytest.raises(HttpError):
        service.users().messages().get(userId="me", id="m1").execute()


def test_thread_keeps_only_labelled_messages(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    thread = {
        "id": "t1",
        "snippet": "hidden reply",
        "messages": [
            _message("m1", "shown", [LABEL]),
            _message("m2", "hidden reply", ["SENT"]),
        ],
    }
    service, _ = _service(
        monkeypatch,
        "gmail",
        _ok(thread),
        _ok({**thread, "messages": thread["messages"][1:]}),
    )
    result = service.users().threads().get(userId="me", id="t1").execute()
    assert [m["id"] for m in result["messages"]] == ["m1"]
    assert "snippet" not in result
    with pytest.raises(HttpError) as excinfo:
        service.users().threads().get(userId="me", id="t1").execute()
    assert excinfo.value.resp.status == 404


def test_attachment_checks_its_message_label(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, http = _service(
        monkeypatch,
        "gmail",
        _ok({"data": "c2VjcmV0", "size": 6}),
        _ok({"labelIds": ["INBOX"]}),
        _ok({"data": "b2s=", "size": 2}),
        _ok({"labelIds": [LABEL]}),
    )
    with pytest.raises(HttpError) as excinfo:
        service.users().messages().attachments().get(
            userId="me", messageId="m2", id="a1"
        ).execute()
    assert excinfo.value.resp.status == 404
    check_uri = http.request_sequence[1][0]
    assert "/users/me/messages/m2?" in check_uri and "fields=labelIds" in check_uri
    allowed = (
        service.users()
        .messages()
        .attachments()
        .get(userId="me", messageId="m1", id="a1")
        .execute()
    )
    assert allowed["data"] == "b2s="


def test_attachment_of_message_already_seen_needs_no_extra_check(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, http = _service(
        monkeypatch,
        "gmail",
        _ok(_message("m1", "shown", [LABEL])),
        _ok({"data": "b2s=", "size": 2}),
    )
    service.users().messages().get(userId="me", id="m1").execute()
    service.users().messages().attachments().get(
        userId="me", messageId="m1", id="a1"
    ).execute()
    assert len(http.request_sequence) == 2


@pytest.mark.parametrize(
    "build_request",
    [
        lambda s: s.users().labels().list(userId="me"),
        lambda s: s.users().settings().filters().list(userId="me"),
        lambda s: s.users().getProfile(userId="me"),
        lambda s: s.users().threads().list(userId="me"),
        lambda s: s.users().history().list(userId="me", startHistoryId="1"),
        lambda s: s.users().drafts().create(userId="me", body={}),
        lambda s: s.users().messages().send(userId="me", body={}),
        lambda s: s.users().messages().modify(userId="me", id="m1", body={}),
        lambda s: s.users().messages().trash(userId="me", id="m1"),
        lambda s: s.users().messages().get(userId="other@example.com", id="m1"),
    ],
)
def test_other_gmail_requests_are_refused_before_sending(monkeypatch, build_request):
    _gates(monkeypatch, label=LABEL)
    service, http = _service(monkeypatch, "gmail")
    with pytest.raises(GateDenied, match="access denied"):
        build_request(service)
    assert http.request_sequence == []


def _batch_reply(parts):
    boundary = "batch_gate"
    chunks = []
    for request_id, body in parts:
        chunks.append(
            f"--{boundary}\nContent-Type: application/http\n"
            f"Content-ID: <response-base + {request_id}>\n\n"
            f"HTTP/1.1 200 OK\nContent-Type: application/json\r\n\r\n{json.dumps(body)}\n"
        )
    return (
        {"status": "200", "content-type": f'multipart/mixed; boundary="{boundary}"'},
        "".join(chunks) + f"--{boundary}--",
    )


def test_batch_members_are_filtered(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, _ = _service(
        monkeypatch,
        "gmail",
        _batch_reply(
            [
                ("m1", _message("m1", "shown", [LABEL])),
                ("m2", _message("m2", "hidden", ["INBOX"])),
            ]
        ),
    )
    results = {}
    batch = service.new_batch_http_request(
        callback=lambda request_id, response, error: results.update(
            {request_id: (response, error)}
        )
    )
    for message_id in ("m1", "m2"):
        batch.add(
            service.users().messages().get(userId="me", id=message_id),
            request_id=message_id,
        )
    batch.execute()
    assert results["m1"][0]["id"] == "m1"
    assert results["m2"][0] is None
    assert (
        isinstance(results["m2"][1], HttpError) and results["m2"][1].resp.status == 404
    )


@pytest.mark.asyncio
async def test_search_tool_sends_label(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, http = _service(
        monkeypatch, "gmail", _ok({"messages": [{"id": "m1", "threadId": "t1"}]})
    )
    result = await _unwrap(search_gmail_messages)(
        service=service, query="invoice", user_google_email=USER
    )
    assert "m1" in result
    assert f"labelIds={LABEL}" in http.request_sequence[0][0]


@pytest.mark.asyncio
async def test_thread_tool_shows_only_labelled_messages(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    thread = {
        "id": "t1",
        "messages": [
            _message("m1", "Visible subject", [LABEL], body="visible body"),
            _message("m2", "Hidden subject", ["INBOX"], body="hidden body"),
        ],
    }
    service, _ = _service(monkeypatch, "gmail", _ok(thread))
    result = await _unwrap(get_gmail_thread_content)(
        service=service, thread_id="t1", user_google_email=USER
    )
    assert "Visible subject" in result and "visible body" in result
    assert "Hidden" not in result and "hidden body" not in result


@pytest.mark.asyncio
async def test_message_tool_refuses_unlabelled_message(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, _ = _service(
        monkeypatch, "gmail", _ok(_message("m2", "Hidden subject", ["INBOX"]))
    )
    with pytest.raises(HttpError) as excinfo:
        await _unwrap(get_gmail_message_content)(
            service=service, message_id="m2", user_google_email=USER
        )
    assert excinfo.value.resp.status == 404


@pytest.mark.asyncio
async def test_attachment_tool_refuses_unlabelled_message(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    monkeypatch.delenv("WORKSPACE_MCP_MAX_FILE_BYTES", raising=False)
    service, http = _service(
        monkeypatch,
        "gmail",
        _ok({"data": "c2VjcmV0", "size": 6}),
        _ok({"labelIds": ["INBOX"]}),
    )
    result = await _unwrap(get_gmail_attachment_content)(
        service=service, message_id="m2", attachment_id="a1", user_google_email=USER
    )
    assert result.startswith("Error: Failed to download attachment")
    assert "404" in result and "c2VjcmV0" not in result
    assert len(http.request_sequence) == 2


@pytest.mark.asyncio
async def test_label_tool_is_refused(monkeypatch):
    _gates(monkeypatch, label=LABEL)
    service, http = _service(monkeypatch, "gmail")
    with pytest.raises(GateDenied):
        await _unwrap(list_gmail_labels)(service=service, user_google_email=USER)
    assert http.request_sequence == []


# --- Calendar --------------------------------------------------------------


def _event(event_id, summary, **extra):
    return {
        "kind": "calendar#event",
        "id": event_id,
        "status": "confirmed",
        "summary": summary,
        "description": f"{summary} agenda",
        "location": f"{summary} room",
        "attendees": [{"email": "bob@example.com"}],
        "hangoutLink": f"https://meet.example/{event_id}",
        "htmlLink": f"https://calendar.example/{event_id}",
        "organizer": {"email": "bob@example.com"},
        "start": {"dateTime": "2026-11-26T10:00:00Z"},
        "end": {"dateTime": "2026-11-26T11:00:00Z"},
        **extra,
    }


EVENTS = {
    "items": [
        _event("e1", "Standup"),
        _event("e2", "Public review", visibility="public"),
        _event("e3", "Doctor", visibility="private"),
        _event("e4", "Board prep", visibility="confidential", transparency="opaque"),
        _event("e5", "Away", eventType="outOfOffice"),
        _event("e6", "Deep work", eventType="focusTime"),
        _event("e7", "Home", eventType="workingLocation"),
        _event("e8", "Bob's birthday", eventType="birthday"),
        _event("e9", "Flight to Paris", eventType="fromGmail"),
    ]
}


def test_calendar_list_keeps_allowed_calendars(monkeypatch):
    _gates(monkeypatch, calendars=f"primary,{TEAM}")
    calendars = {
        "items": [
            {"id": USER, "summary": "Me", "primary": True},
            {"id": TEAM, "summary": "Team"},
            {"id": "boss@example.com", "summary": "Boss"},
        ]
    }
    service, _ = _service(monkeypatch, "calendar", _ok(calendars))
    result = service.calendarList().list().execute()
    assert [c["id"] for c in result["items"]] == [USER, TEAM]


def test_primary_is_listed_only_when_allowed(monkeypatch):
    _gates(monkeypatch, calendars=TEAM)
    calendars = {"items": [{"id": USER, "primary": True}, {"id": TEAM}]}
    service, _ = _service(monkeypatch, "calendar", _ok(calendars))
    assert [c["id"] for c in service.calendarList().list().execute()["items"]] == [TEAM]


def test_events_show_regular_meetings_and_busy_private_ones(monkeypatch):
    _gates(monkeypatch, calendars=TEAM)
    service, http = _service(monkeypatch, "calendar", _ok(EVENTS))
    items = service.events().list(calendarId=TEAM).execute()["items"]
    assert [e["id"] for e in items] == ["e1", "e2", "e3", "e4"]
    assert items[0] == EVENTS["items"][0]
    for busy in items[2:]:
        assert busy["summary"] == "Busy"
        assert busy["visibility"] == "private"
        assert set(busy) <= {
            "kind",
            "id",
            "status",
            "start",
            "end",
            "transparency",
            "summary",
            "visibility",
        }
    assert "team%40group.calendar.google.com" in http.request_sequence[0][0]


def test_event_search_drops_private_events(monkeypatch):
    _gates(monkeypatch, calendars=TEAM)
    service, _ = _service(monkeypatch, "calendar", _ok(EVENTS))
    items = service.events().list(calendarId=TEAM, q="doctor").execute()["items"]
    assert [e["id"] for e in items] == ["e1", "e2"]


def test_single_event_rules(monkeypatch):
    _gates(monkeypatch, calendars=TEAM)
    service, _ = _service(
        monkeypatch,
        "calendar",
        _ok(_event("e3", "Doctor", visibility="private")),
        _ok(_event("e5", "Away", eventType="outOfOffice")),
    )
    busy = service.events().get(calendarId=TEAM, eventId="e3").execute()
    assert busy["summary"] == "Busy" and "description" not in busy
    with pytest.raises(HttpError) as excinfo:
        service.events().get(calendarId=TEAM, eventId="e5").execute()
    assert excinfo.value.resp.status == 404


@pytest.mark.parametrize(
    "build_request",
    [
        lambda s: s.events().list(calendarId="primary"),
        lambda s: s.events().list(calendarId="boss@example.com"),
        lambda s: s.events().get(
            calendarId="TEAM@group.calendar.google.com", eventId="e1"
        ),
        lambda s: s.freebusy().query(body={"items": [{"id": TEAM}]}),
        lambda s: s.events().insert(calendarId=TEAM, body={}),
        lambda s: s.events().instances(calendarId=TEAM, eventId="e1"),
        lambda s: s.calendars().get(calendarId=TEAM),
        lambda s: s.acl().list(calendarId=TEAM),
        lambda s: s.settings().list(),
    ],
)
def test_other_calendar_requests_are_refused_before_sending(monkeypatch, build_request):
    _gates(monkeypatch, calendars=TEAM)
    service, http = _service(monkeypatch, "calendar")
    with pytest.raises(GateDenied, match="access denied"):
        build_request(service)
    assert http.request_sequence == []


@pytest.mark.asyncio
async def test_get_events_tool_output(monkeypatch):
    _gates(monkeypatch, calendars=TEAM)
    service, _ = _service(monkeypatch, "calendar", _ok(EVENTS))
    result = await _unwrap(get_events)(
        service=service, user_google_email=USER, calendar_id=TEAM, detailed=True
    )
    assert "Standup agenda" in result and "Busy" in result
    for hidden in (
        "Doctor",
        "Board prep",
        "Away",
        "Deep work",
        "Home",
        "birthday",
        "Paris",
    ):
        assert hidden not in result


@pytest.mark.asyncio
async def test_list_calendars_tool_output(monkeypatch):
    _gates(monkeypatch, calendars=TEAM)
    calendars = {
        "items": [
            {"id": TEAM, "summary": "Team"},
            {"id": "boss@example.com", "summary": "Boss"},
        ]
    }
    service, _ = _service(monkeypatch, "calendar", _ok(calendars))
    result = await _unwrap(list_calendars)(service=service, user_google_email=USER)
    assert "Team" in result and "Boss" not in result
