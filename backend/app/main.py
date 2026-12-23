from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.extra import router as extra_router
from app.api.routes import router
from app.services.auth import require_role, seed_users
from app.config import settings
from app.db import SessionLocal, init_db
from app.services.store import backfill_content_hashes

app = FastAPI(
    title="NeuroTrace API",
    description="Graph neural network fraud-ring detection and investigation API.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)



@app.middleware("http")
async def csrf_guard(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        site = request.headers.get("sec-fetch-site")
        origin = request.headers.get("origin")

        if site is not None and site not in {"same-origin", "none"}:
            # Permit cross-site requests only from configured trusted origins.
            if origin not in settings.cors_origin_list:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-site request refused."}
                )

    if (
        settings.auth_required
        and request.url.path.startswith("/api/")
        and request.url.path not in {
            "/api/health",
            "/api/auth/login",
            "/api/auth/status",
        }
    ):
        minimum = (
            "viewer"
            if request.method in {"GET", "OPTIONS"}
            else "investigator"
        )
        try:
            require_role(request, minimum)
        except StarletteHTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
            )

    return await call_next(request)


@app.exception_handler(StarletteHTTPException)
async def http_error(_, exc: StarletteHTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_error(_, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Request validation failed.", "errors": exc.errors()})


@app.on_event("startup")
def on_startup():
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    session = SessionLocal()
    try:
        backfill_content_hashes(session)
    finally:
        session.close()
    seed_users()


app.include_router(router)
app.include_router(extra_router)
