"""Same-origin FastAPI API for scoped, local review of public research data."""

from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Lock
import time

from fastapi import FastAPI, HTTPException, Path as RoutePath, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from .scoring import DATASET_ID, ROOT, SOURCE_BYTES, FrozenReviewerModel, input_digest, pin
from .storage import Conflict, DataUnavailable, ReviewStore


SESSION_SECONDS = 8 * 60 * 60
HISTORICAL_PIN = "24a62c37157ed4c8a7204cd84353446ed796fc21c822e0ff097c746dee6a7605"
COOKIE = "fraud_review_session"
VERDICTS = {"dismiss", "escalate", "inconclusive"}
REASONS = {"model_signal", "insufficient_context", "low_signal", "recheck_required"}


@dataclass(frozen=True)
class Settings:
    database_url: str
    model_run: Path
    web_build: Path
    work_dir: Path
    operator_key: str
    reviewer_key: str
    port: int
    source: Path | None = None
    historical: Path | None = None


class Sessions:
    def __init__(self, operator_key, reviewer_key):
        if min(len(operator_key), len(reviewer_key)) < 32 or operator_key == reviewer_key:
            raise ValueError("Use independent, randomly generated keys of at least 32 characters")
        self.keys = {"operator": self._hash(operator_key), "reviewer": self._hash(reviewer_key)}
        self.sessions = {}
        self.attempts = deque()
        self.lock = Lock()

    @staticmethod
    def _hash(value):
        return hashlib.sha256(value.encode()).digest()

    def _active(self, now):
        self.sessions = {key: pair for key, pair in self.sessions.items() if now < pair[1]}

    def login(self, supplied):
        now = time.monotonic()
        with self.lock:
            while self.attempts and now - self.attempts[0] > 60:
                self.attempts.popleft()
            if len(self.attempts) >= 12:
                raise HTTPException(429, "Too many sign-in attempts. Wait one minute before trying again.")
            self.attempts.append(now)
            digested = self._hash(supplied)
            role = next((name for name, key in self.keys.items() if hmac.compare_digest(key, digested)), None)
            if role is None:
                raise HTTPException(401, "Access key was rejected")
            self._active(now)
            if len(self.sessions) >= 64:
                raise HTTPException(429, "The local session limit has been reached")
            token = secrets.token_urlsafe(32)
            self.sessions[self._hash(token)] = (role, now + SESSION_SECONDS)
            return token, role

    def role(self, request, required=None):
        token = request.cookies.get(COOKIE, "")
        with self.lock:
            self._active(time.monotonic())
            entry = self.sessions.get(self._hash(token))
        if not entry:
            raise HTTPException(401, "Sign in to open the reviewer workspace")
        if required is not None and entry[0] != required:
            raise HTTPException(403, "This action requires operator authorization")
        return entry[0]

    def logout(self, token):
        with self.lock:
            self.sessions.pop(self._hash(token), None)


async def small_json(request, fields):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send a JSON request")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 4096:
            raise HTTPException(413, "The request exceeds the 4 KiB limit")
        data.extend(chunk)

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Repeated field names")
        return result

    try:
        value = json.loads(data, object_pairs_hook=unique)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise HTTPException(422, "Invalid JSON request") from error
    if not isinstance(value, dict) or set(value) != fields:
        raise HTTPException(422, "The request fields do not match the operation")
    return value


def research_catalog(historical_path):
    basis = ROOT / "reports/independent_ulb_2026_12_05/benchmark-result.json"
    baseline = json.loads(basis.read_bytes())
    result = {
        "benchmarks": [{"name": "ULB / Worldline frozen benchmark", "scope": baseline["evaluation_scope"],
                        "revision": baseline["revision"], "source_sha256": baseline["source_sha256"],
                        "development_support": baseline["development_support"],
                        "support_minima_met": baseline["support_minima_met"], "metrics": baseline["metrics"]}],
        "historical": None,
        "additional_experiments": [],
    }
    if historical_path is not None:
        historical = json.loads(pin(historical_path, HISTORICAL_PIN))
        result["historical"] = {
            "label": "Historical v5 Random Forest · Synthetic development sources",
            "model_sha256": historical["model_sha256"], "operating_points": historical["operating_points_on_test"],
            "test_cohort_metrics": historical["test_cohort_metrics"],
        }
    ulb_path = ROOT / "reports/ulb_consolidated_2026_12_05/summary.json"
    if ulb_path.is_file():
        ulb = json.loads(ulb_path.read_bytes())
        if isinstance(ulb.get("models"), list) and ulb.get("rows") and ulb.get("fraud") is not None:
            rows = []
            for model in ulb["models"]:
                capacity = model.get("capacities", {}).get("hourly_5_per_1000", {})
                rows.append({"name": model.get("name"), "family": model.get("family"),
                             "treatment": model.get("treatment"), "features": model.get("feature_set"),
                             "seed": model.get("seed"), "ap": model.get("average_precision"),
                             "roc": model.get("roc_auc"), "reviews": capacity.get("reviews"),
                             "fraud_found": capacity.get("tp"), "precision": capacity.get("precision"),
                             "recall": capacity.get("recall")})
            result["additional_experiments"].append({"name": "ULB threshold and imbalance treatments", "scope": "Real historical payments · public research benchmark",
                                                      "rows": ulb["rows"], "fraud": ulb["fraud"], "arms": rows})
    handbook_path = ROOT / "reports/handbook_2026_12_05/benchmark-result.json"
    if handbook_path.is_file():
        handbook = json.loads(handbook_path.read_bytes())
        if isinstance(handbook.get("arms"), dict) and handbook.get("final_rows") and handbook.get("final_fraud_labels") is not None:
            rows = []
            for name, arm in handbook["arms"].items():
                capacity = arm.get("daily_capacity", {}).get("50", {})
                ranking = arm.get("ranking", {})
                rows.append({"name": name, "ap": ranking.get("average_precision"), "roc": ranking.get("roc_auc"),
                             "reviews": capacity.get("alerts"), "fraud_found": capacity.get("tp"),
                             "precision": capacity.get("precision"), "recall": capacity.get("recall")})
            result["additional_experiments"].append({"name": "Fraud Detection Handbook temporal experiment", "scope": "Independent synthetic benchmark · 50 transactions per day",
                                                      "rows": handbook["final_rows"], "fraud": handbook["final_fraud_labels"], "arms": rows})
    return result


def create_app(settings: Settings):
    sessions = Sessions(settings.operator_key, settings.reviewer_key)
    store = ReviewStore(settings.database_url)
    import_lock = Lock()
    allowed_origins = {f"http://127.0.0.1:{settings.port}", f"http://localhost:{settings.port}"}

    @asynccontextmanager
    async def lifespan(app):
        if not (settings.web_build / "index.html").is_file():
            raise RuntimeError("Build the React assets before starting the reviewer application")
        settings.work_dir.mkdir(parents=True, exist_ok=True)
        app.state.model = FrozenReviewerModel(settings.model_run)
        app.state.catalog = research_catalog(settings.historical)
        store.initialize()
        yield

    app = FastAPI(title="Fraud Research Workbench", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/assets", StaticFiles(directory=settings.web_build / "assets", check_dir=False))

    @app.middleware("http")
    async def security(request, call_next):
        if request.method in ("POST", "DELETE") and (
            request.headers.get("origin") not in allowed_origins
            or request.headers.get("x-reviewer-intent") != "local-review"
        ):
            return JSONResponse({"detail": "A same-origin reviewer request is required"}, status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; "
            "base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(DataUnavailable)
    async def unavailable(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(Conflict)
    async def conflict(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    def index():
        return FileResponse(settings.web_build / "index.html")

    @app.post("/api/session")
    async def login(request: Request):
        payload = await small_json(request, {"key"})
        if not isinstance(payload["key"], str) or not 1 <= len(payload["key"]) <= 150:
            raise HTTPException(422, "Provide the local reviewer access key")
        token, role = sessions.login(payload["key"])
        sessions.logout(request.cookies.get(COOKIE, ""))
        response = JSONResponse({"role": role})
        # This server is restricted to loopback HTTP. Secure requires HTTPS.
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=SESSION_SECONDS)
        return response

    @app.get("/api/session")
    def session(request: Request):
        return {"role": sessions.role(request)}

    @app.delete("/api/session")
    def logout(request: Request):
        sessions.logout(request.cookies.get(COOKIE, ""))
        response = JSONResponse({"signed_out": True})
        response.delete_cookie(COOKIE)
        return response

    @app.get("/api/home")
    def home(request: Request):
        role = sessions.role(request)
        return {"role": role, "dataset": store.status(), "catalog": request.app.state.catalog,
                "registry": request.app.state.model.registry(), "has_local_source": settings.source is not None}

    def import_locked(model, source, actor):
        status = store.status()["status"]
        if status == "ready":
            raise Conflict("The authorized release has already been imported")
        if status != "authorized":
            raise DataUnavailable("The research dataset authorization is unavailable")
        try:
            scored = model.score_release(source)
        except (OSError, ValueError) as error:
            raise HTTPException(422, "The supplied file differs from the authorized ULB release") from error
        store.install(scored, actor)
        return {"dataset_id": DATASET_ID, "rows": scored.metadata["performance"]["cohort"]["eligible_rows"]}

    @app.post("/api/import/local")
    def import_local(request: Request):
        role = sessions.role(request, "operator")
        if settings.source is None:
            raise HTTPException(404, "No approved file was configured for local import")
        if not import_lock.acquire(blocking=False):
            raise HTTPException(409, "Another import is in progress")
        try:
            return import_locked(request.app.state.model, settings.source, role)
        finally:
            import_lock.release()

    @app.post("/api/import/upload")
    async def import_upload(request: Request):
        role = sessions.role(request, "operator")
        if request.headers.get("content-type", "").split(";")[0].strip() not in ("text/csv", "application/octet-stream"):
            raise HTTPException(415, "Upload the uncompressed authorized CSV release")
        if request.headers.get("content-length") != str(SOURCE_BYTES):
            raise HTTPException(413, "The upload size must match the authorized release")
        if not import_lock.acquire(blocking=False):
            raise HTTPException(409, "Another import is in progress")
        try:
            with TemporaryDirectory(prefix="reviewer-upload-", dir=settings.work_dir) as folder:
                path = Path(folder) / "review-source.csv"
                length = 0
                with path.open("xb") as output:
                    async for chunk in request.stream():
                        length += len(chunk)
                        if length > SOURCE_BYTES:
                            raise HTTPException(413, "The upload exceeds the authorized release size")
                        output.write(chunk)
                return await run_in_threadpool(import_locked, request.app.state.model, path, role)
        finally:
            import_lock.release()

    @app.delete("/api/authorization")
    def revoke(request: Request):
        role = sessions.role(request, "operator")
        store.revoke(role)
        return {"status": "revoked"}

    @app.get("/api/evidence")
    def evidence(request: Request):
        sessions.role(request)
        return store.evidence()

    @app.get("/api/queue")
    def queue(request: Request, state: str = Query("pending", pattern="^(pending|all|completed)$"),
              window: int | None = Query(None, ge=0, le=1000), limit: int = Query(25, ge=1, le=100),
              offset: int = Query(0, ge=0, le=1000)):
        sessions.role(request)
        return store.queue(state, window, limit, offset)

    @app.get("/api/cases/{row_id}")
    def case(request: Request, row_id: int = RoutePath(ge=0, le=300_000)):
        sessions.role(request)
        data, history = store.case(row_id)
        values = data.pop("features")
        if input_digest(values, data["elapsed"], row_id) != data["input_sha256"]:
            raise HTTPException(409, "The stored case predictors do not match the original input digest")
        data["explanation"] = request.app.state.model.explain(values)
        return {"case": data, "history": history, "registry": request.app.state.model.registry()}

    @app.post("/api/cases/{row_id}/reviews")
    async def review(request: Request, row_id: int = RoutePath(ge=0, le=300_000)):
        role = sessions.role(request)
        data = await small_json(request, {"revision", "verdict", "reason"})
        if (type(data["revision"]) is not int or not 0 <= data["revision"] <= 1_000_000
                or not isinstance(data["verdict"], str) or data["verdict"] not in VERDICTS
                or not isinstance(data["reason"], str) or data["reason"] not in REASONS):
            raise HTTPException(422, "Select a valid disposition and review reason")
        revision = await run_in_threadpool(store.review, role, row_id, data["revision"], data["verdict"], data["reason"])
        return {"revision": revision}

    @app.get("/api/history")
    def history(request: Request):
        sessions.role(request)
        return {"reviews": store.history()}

    @app.post("/api/exports")
    def exports(request: Request):
        role = sessions.role(request, "operator")
        return JSONResponse(store.export(role), headers={"Content-Disposition": 'attachment; filename="fraud-assessment.json"'})

    @app.get("/api/audit")
    def audit(request: Request):
        sessions.role(request, "operator")
        return {"events": store.audit()}

    return app
