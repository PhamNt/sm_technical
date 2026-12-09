"""Minimal HTTP adapter around the Python routing service."""

from contextlib import asynccontextmanager

import networkx as nx
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from backend.routing.service import LocationNotFound, RoutingService, SnapshotError
from backend.app.dashboard import router as dashboard_router, DEVELOPMENT_ORIGINS
from backend.app.replay import DashboardService, DashboardError
from backend.app.sandbox import router as sandbox_router
from backend.sandbox.session import SandboxError, SessionRegistry


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin_location_id: str = Field(min_length=1)
    destination_location_id: str = Field(min_length=1)
    departure_datetime: str = Field(min_length=1)


def create_app(service=None, dashboard=None, sandbox=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.routing = service if service is not None else RoutingService.from_artifacts()
        app.state.dashboard = dashboard if dashboard is not None else DashboardService(app.state.routing)
        app.state.sandbox = sandbox if sandbox is not None else SessionRegistry()
        try:
            yield
        finally:
            app.state.dashboard.close()
            app.state.sandbox.close()

    app = FastAPI(title="SmartLogistics NYC",version="dashboard-v1",lifespan=lifespan)
    app.add_middleware(CORSMiddleware,allow_origins=list(DEVELOPMENT_ORIGINS),
                       allow_methods=["GET","POST","DELETE"],allow_headers=["Content-Type"],allow_credentials=False)
    app.include_router(dashboard_router)
    app.include_router(sandbox_router)

    @app.exception_handler(SandboxError)
    async def sandbox_error(request, error):
        return JSONResponse(status_code=error.status, content={"detail": {"code": error.code, "message": str(error)}})

    @app.exception_handler(DashboardError)
    async def dashboard_error(request,error):
        return JSONResponse(status_code=error.status,content={"detail":{"code":error.code,"message":error.message}})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request,error):
        if request.url.path.startswith("/dashboard/"):
            return JSONResponse(status_code=422,content={"detail":{"code":"request_validation_failed","message":"Invalid dashboard request",
                                                       "errors":jsonable_encoder(error.errors())}})
        return await request_validation_exception_handler(request,error)

    @app.exception_handler(OSError)
    @app.exception_handler(ValueError)
    async def artifact_error(request,error):
        if request.url.path.startswith("/dashboard/"):
            return JSONResponse(status_code=503,content={"detail":{"code":"artifact_verification_failed","message":"Verified dashboard data unavailable"}})
        raise error

    @app.get("/health")
    def health():
        routing = app.state.routing
        return {"status": "ok", "locations": len(routing.list_locations()), "model_sha256": routing.model_sha256,
                "graph_sha256": routing.graph_sha256, "cached_snapshots": routing.cached_snapshot_count}

    @app.get("/locations")
    def locations():
        return {"locations": app.state.routing.list_locations(), "provenance": app.state.routing.scenario_provenance,
                "semantics": "Scenario roles on real road nodes, not verified real businesses"}

    @app.get("/locations/{location_id}")
    def location(location_id: str):
        try:
            return app.state.routing.location(location_id)
        except LocationNotFound as error:
            raise HTTPException(404, str(error)) from error

    @app.post("/routing/route")
    def route(request: RouteRequest):
        try:
            return app.state.routing.route(request.origin_location_id, request.destination_location_id, request.departure_datetime)
        except (LocationNotFound, nx.NodeNotFound) as error:
            raise HTTPException(404, str(error)) from error
        except nx.NetworkXNoPath as error:
            raise HTTPException(409, str(error)) from error
        except SnapshotError as error:
            raise HTTPException(503, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    return app


app = create_app()
