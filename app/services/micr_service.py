import numpy as np
import cv2
from fastapi.responses import JSONResponse
from app.config import Settings
from app.utils.image_utils import crop_micr_line, detect_micr_text, split_micr_by_non_digits, extract_micr_details_from_parts

settings = Settings()

async def process_micr(file):
    image_data = await file.read()
    nparr = np.frombuffer(image_data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Step 1: Crop the MICR line region
    micr_image = crop_micr_line(image)

    # Step 2: Perform OCR on the cropped MICR line
    micr_text = detect_micr_text(micr_image)

    # Step 3: Split the MICR text by non-digit characters
    split_parts = split_micr_by_non_digits(micr_text)

    # Step 4: Extract MICR details from the parts
    micr_details = extract_micr_details_from_parts(split_parts, micr_text)
    return JSONResponse(content=micr_details)
