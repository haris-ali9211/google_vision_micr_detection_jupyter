import cv2
import numpy as np
from google.cloud import vision
import os
import re
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

# Authenticate the Vision API Client
google_credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

client = vision.ImageAnnotatorClient()
app = FastAPI()

# Allow CORS for all origins (optional)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update this in production to limit access
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def crop_micr_line(image: np.ndarray):
    """Crops the MICR line from the bottom of the cheque."""
    if image is None:
        raise ValueError("Error: Unable to load image.")

    # Convert to grayscale for easier processing
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Crop the bottom 15% of the image (MICR region is usually at the bottom)
    height, width = gray.shape
    micr_region = gray[int(height * 0.80):height, 0:width]

    return micr_region

def detect_micr_text(image: np.ndarray):
    """Uses Google Vision API to detect text from the MICR line."""
    _, encoded_image = cv2.imencode(".jpg", image)
    content = encoded_image.tobytes()

    # Use the Vision API to perform OCR
    vision_image = vision.Image(content=content)
    response = client.text_detection(image=vision_image)
    texts = response.text_annotations

    if not texts:
        return None

    # Extract all detected text
    extracted_text = texts[0].description
    micr_line = extract_micr_line(extracted_text)
    return micr_line

def extract_micr_line(text):
    """Filter and return only the MICR line from the extracted text."""
    lines = text.split('\n')
    for line in lines:
        if any(char in line for char in "0123456789<>⑈⑆"):  # MICR characters
            return line.strip()
    return "No MICR line detected."

def split_micr_by_non_digits(micr_text):
    split_parts = re.split(r'\D+', micr_text)
    return [part for part in split_parts if part]

def extract_micr_details_from_parts(parts, micr_text):
    if len(parts) < 4:
        raise ValueError("Insufficient parts in the MICR data.")

    cheque_number = parts[0]
    bank_branch_code = parts[1]
    account_number = parts[2]
    transaction_code = parts[3]

    bank_code = bank_branch_code[:3]
    branch_code = bank_branch_code[3:]

    document_type = transaction_code[:2]
    currency_code = transaction_code[-1]

    return {
        "Micr Text": micr_text,
        "Cheque Number": cheque_number,
        "Bank Code": bank_code,
        "Branch Code": branch_code,
        "Account Number": account_number,
        "Document Type": document_type,
        "Currency Code": currency_code
    }

@app.post("/extract_micr/")
async def extract_micr(file: UploadFile = File(...)):
    """Endpoint to process an uploaded cheque image and extract MICR details."""
    # Read the uploaded file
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
