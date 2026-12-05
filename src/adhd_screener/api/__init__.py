import secrets
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.sessions import SessionMiddleware

from adhd_screener.app.bootstrap import Services, build
from adhd_screener.app.worker import run_forever

from . import patient


def _error(code: int, detail: str) -> Callable[[Request, Exception], Response]:
    return lambda request, exc: JSONResponse({"detail": detail}, code)


def create_app(services: Services | None = None, *, worker: bool = True) -> FastAPI:
    services = services or build()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if worker:
            threading.Thread(target=run_forever, args=(services,), daemon=True).start()
        yield

    app = FastAPI(lifespan=lifespan)
    app.state.services = services
    secret = services.config.api.session_secret.get_secret_value()
    app.add_middleware(
        SessionMiddleware,
        secret_key=secret or secrets.token_hex(),
        https_only=services.config.api.cookie_secure,
    )

    app.add_exception_handler(RequestValidationError, _error(422, "invalid request"))
    app.add_exception_handler(KeyError, _error(404, "not found"))
    app.add_exception_handler(ValueError, _error(409, "conflict"))
    app.include_router(patient.router)
    return app
