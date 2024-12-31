from datetime import datetime, timedelta

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.config import Settings

security = HTTPBearer()
settings = Settings()


def validate_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.SECRET_TOKEN,
            algorithms=[settings.ALGORITHM]
        )
        # Check if client_id and client_secret exist in the payload
        if "client_id" not in payload or "client_secret" not in payload:
            raise HTTPException(status_code=401, detail="Invalid token: Missing client_id or client_secret")
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired")
    except jwt.InvalidTokenError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Token validation error: {str(e)}")
    return payload


def create_token(client_id: str, client_secret: str):
    payload = {
        "client_id": client_id,
        "client_secret": client_secret,
        "exp": datetime.utcnow() + timedelta(seconds=int(settings.TOKEN_EXPIRE)),  # Expiry
    }
    token = jwt.encode(payload, settings.SECRET_TOKEN, algorithm=settings.ALGORITHM)
    return {"token": token, "token_type": "bearer", "expires_in": int(settings.TOKEN_EXPIRE)}
