from adhd_screener.app.bootstrap import Services
from adhd_screener.contracts import AnalysisInput


def _input(services: Services, session_id: str) -> AnalysisInput:
    session = services.sessions.get(session_id)
    turns = services.sessions.transcript(session_id).patient_turns()
    return AnalysisInput(
        patient_turns=tuple(t.text for t in turns),
        population=session.population,
        source=session.code,
    )


def run_analysis(services: Services, session_id: str) -> int:
    report = services.analyzer.analyze(
        _input(services, session_id), services.cards.list("accepted")
    )
    provenance = report.provenance.model_copy(
        update={"anonymiser": services.anonymiser.name}
    )
    revision = services.reports.add(
        session_id, report.model_copy(update={"provenance": provenance})
    )
    services.jobs.enqueue("judge", {"session_id": session_id, "revision": revision})
    return revision


def run_judge(services: Services, session_id: str, revision: int) -> int:
    """Store the judged revision of `revision`; a duplicate job adds nothing."""
    for rev in services.reports.list(session_id):
        if rev < revision:
            continue
        judged = services.reports.get(session_id, rev)
        if judged.provenance.judge_pass is not None:
            return rev
    report = services.reports.get(session_id, revision)
    return services.reports.add(
        session_id, services.judge.judge_report(_input(services, session_id), report)
    )
