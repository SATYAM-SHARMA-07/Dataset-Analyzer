import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .routes.api import router


def load_local_env() -> None:
    """Load simple KEY=VALUE pairs from backend/.env without overwriting real env vars."""
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not env_file.is_file():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key.replace("_", "").isalnum():
            os.environ.setdefault(key, value.strip().strip('"\''))


load_local_env()


def cors_origins() -> list[str]:
    """Read a comma-separated CORS allow-list from the environment."""
    default = "http://localhost:5173,http://127.0.0.1:5173"
    origins = [
        origin.strip().rstrip("/")
        for origin in os.getenv("CORS_ORIGINS", default).split(",")
        if origin.strip()
    ]
    if "*" in origins:
        raise ValueError("CORS_ORIGINS must list explicit origins; '*' is not allowed.")
    return origins


app = FastAPI(
    title="ML Studio API",
    version="1.0.0"
)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Include API routes
app.include_router(router)


# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "ML Studio API is running",
        "docs": "/docs"
    }


# Global exception handler
@app.exception_handler(Exception)
async def safe_errors(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected server error occurred. Please try again."
        },
    )
