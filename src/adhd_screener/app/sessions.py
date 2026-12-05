from adhd_screener.app.bootstrap import Services
from adhd_screener.contracts import Job


def close_session(services: Services, session_id: str) -> Job | None:
    services.chatbot.close(session_id)
    pending = services.jobs.list("queued") + services.jobs.list("running")
    if services.reports.list(session_id) or any(
        j.kind == "analyse" and j.payload["session_id"] == session_id for j in pending
    ):
        return None
    return services.jobs.enqueue("analyse", {"session_id": session_id})
