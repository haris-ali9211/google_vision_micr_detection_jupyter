from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.config import settings

router = APIRouter()


@router.get("/get-env/")
async def get_env():
    """Retrieve specific environment variables."""
    return JSONResponse(
        content={"environment_variables": {"IMAGE_COMPRESSION": settings.IMAGE_COMPRESSION}}
    )
