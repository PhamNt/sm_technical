"""Serve the built dashboard and API from one origin in the cloud."""

from fastapi.staticfiles import StaticFiles

from backend.app.main import create_app
from ml.preprocess import ROOT


app = create_app()
# Register last so API routes keep priority over static files.
app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="frontend")
