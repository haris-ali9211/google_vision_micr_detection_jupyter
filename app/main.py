from fastapi import FastAPI, Depends
from starlette.middleware.cors import CORSMiddleware

from app.config import Settings
from app.routes import cheque, misc, token
from app.utils.token_utils import validate_token

app = FastAPI(title="Cheque Processing API")

settings = Settings()

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cheque.router, prefix="/cheque", tags=["Cheque"], dependencies=[Depends(validate_token)])
app.include_router(misc.router, prefix="/misc", tags=["Miscellaneous"], dependencies=[Depends(validate_token)])
app.include_router(token.router, prefix="/token", tags=["Token"])

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
