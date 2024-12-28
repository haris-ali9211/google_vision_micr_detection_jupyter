from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.micr_service import process_micr
from app.services.cheque_service import process_cheque_gpt
from pydantic import BaseModel, HttpUrl


router = APIRouter()

# @router.post("/extract-micr/")
# async def extract_micr(file: UploadFile = File(...)):
#     try:
#         return await process_micr(file)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


class ProcessChequeGPTRequest(BaseModel):
    image_url: HttpUrl
@router.post("/process-cheque-gpt/")
async def process_cheque_gpt_route(request: ProcessChequeGPTRequest):
    try:
        return await process_cheque_gpt(request.image_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
