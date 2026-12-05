from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import StringConstraints

from adhd_screener.app.bootstrap import Services
from adhd_screener.app.sessions import close_session
from adhd_screener.contracts import PatientSession

router = APIRouter()
PAGE = Path(__file__).parent / "static/chat.html"
MAX_MESSAGE = 4000
Message = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE)
]
GREETING = "Dzień dobry. Jak wyglądał Twój ostatni weekend? Chętnie posłucham."


def services(request: Request) -> Services:
    return request.app.state.services


def _usable(session: PatientSession | None) -> PatientSession:
    now = datetime.now(UTC)
    if session is None or session.status == "closed" or session.expires_at <= now:
        raise HTTPException(410)
    return session


def current(request: Request) -> PatientSession:
    """The session of the patient cookie (set by `start`)."""
    if request.session.get("role") != "patient":
        raise HTTPException(401)
    try:
        session = services(request).sessions.get(request.session["session_id"])
    except KeyError:  # the session was erased: same answer as a closed one
        raise HTTPException(410) from None
    return _usable(session)


@router.get("/p", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(PAGE)


@router.post("/api/patient/session")
def start(request: Request, token: Annotated[str, Body(embed=True)]) -> None:
    session = _usable(services(request).sessions.by_token(token))
    request.session.clear()
    request.session.update({"role": "patient", "session_id": session.id})


@router.post("/api/patient/consent")
def consent(
    request: Request, session: Annotated[PatientSession, Depends(current)]
) -> dict[str, str]:
    if not session.consented:
        services(request).sessions.consent(session.id)
        services(request).sessions.add_turn(session.id, "assistant", GREETING)
    return {"reply": GREETING}


@router.post("/api/patient/messages")
def message(
    request: Request,
    session: Annotated[PatientSession, Depends(current)],
    text: Annotated[Message, Body(embed=True)],
) -> dict[str, str]:
    if not session.consented:
        raise HTTPException(409)
    return {"reply": services(request).chatbot.reply(session.id, text)}


@router.post("/api/patient/close")
def close(
    request: Request, session: Annotated[PatientSession, Depends(current)]
) -> None:
    close_session(services(request), session.id)
