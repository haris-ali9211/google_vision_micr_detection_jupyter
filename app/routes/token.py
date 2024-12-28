from fastapi import APIRouter, HTTPException

from app.schemas.token import TokenRequest
from app.utils.token_utils import create_token

router = APIRouter()


@router.post("/generate-token/")
async def generate_token(request: TokenRequest):
    """Generate a JWT token with client_id and client_secret."""
    try:
        return create_token(client_id=request.client_id, client_secret=request.client_secret)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
