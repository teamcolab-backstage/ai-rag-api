"""Health check routers — GET /-/health and GET /-/metrics"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/-")


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/ready")
async def ready():
    return {"status": "ready"}


@router.get("/metrics")
async def metrics():
    """Prometheus-style text metrics (extend with prometheus_client if needed)."""
    return JSONResponse(content={"info": "metrics endpoint — extend with prometheus_client"})
