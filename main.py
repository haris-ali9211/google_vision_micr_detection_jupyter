import cv2
import numpy as np
from google.cloud import vision
import os
import re
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import requests
from pydantic import BaseModel

load_dotenv()

# Authenticate the Vision API Client
google_credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

# Load GPT API key from environment variables
GPT_API_KEY = os.getenv("GPT_API_KEY")
if not GPT_API_KEY:
    raise ValueError("GPT_API_KEY not found in environment variables.")

client = vision.ImageAnnotatorClient()
app = FastAPI()

# Allow CORS for all origins (optional)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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

def extract_text(image):
    """Uses Google Vision API to detect text."""
    # Ensure the image is encoded as bytes
    _, encoded_image = cv2.imencode(".jpg", image)
    content = encoded_image.tobytes()

    # Create a Vision API image object
    vision_image = vision.Image(content=content)

    # Make a request to the Vision API
    response = client.text_detection(image=vision_image)
    texts = response.text_annotations

    if not texts:
        return None

    # Extract all detected text
    return texts[0].description.strip()

def load_image_from_bytes(image_bytes):
    """
    Load an image from bytes and convert it to grayscale.
    """
    image = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(image, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Error: Unable to load image from bytes.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def extract_cheque_regions(gray_image):
    """
    Crop specific regions from the image based on predefined proportions.
    """
    height, width = gray_image.shape

    # Define bottom and middle regions
    cheque_micr = gray_image[int(height * 0.80):, :]
    middle_region = gray_image[int(height * 0.30):int(height * 0.80), :]

    # Split the middle region
    middle_width = middle_region.shape[1]
    right_middle = middle_region[:, int(middle_width * 0.70):]

    # Further split the right middle region (Right 30% of Middle 60%) horizontally into 60:40
    right_middle_height = right_middle.shape[0]
    cheque_amount_numbers = right_middle[:int(right_middle_height * 0.60), :]

    return {
        "cheque_micr": cheque_micr,
        "cheque_amount_numbers": cheque_amount_numbers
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

@app.post("/process-cheque/")
async def process_cheque(file: UploadFile = File(...)):
    """
    Endpoint to process cheque images and extract regions and text.
    """
    try:
        # Read the uploaded file
        image_bytes = await file.read()
        gray_image = load_image_from_bytes(image_bytes)

        # Extract regions
        regions = extract_cheque_regions(gray_image)
        response_data = {}

        # Extract text from each region
        for key, region in regions.items():
            extracted_text = extract_text(region)
            response_data[key] = {
                "region": key,
                "extracted_text": extracted_text if extracted_text else "No text detected"
            }

        return JSONResponse(content=response_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



class ChequeRequest(BaseModel):
    image_url: str


@app.post("/process-cheque-gpt/")
async def process_cheque_gpt(request: ChequeRequest):
    """
    Endpoint to process a cheque image via GPT API.
    """
    try:
        # Prepare payload for GPT API
        payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content":"You are a specialized language model designed to extract data from cheque images with absolute precision. Task: Extract Data from Cheques. The focus is on extracting the MICR Code and other details like stamps, signatures, IBAN number, date, payee name, amount, account holder name, and cheque numbers. Definition of MICR Code: The MICR (Magnetic Ink Character Recognition) code is a sequence of digits and symbols printed in magnetic ink at the bottom of cheques, essential for banking operations. It is divided into distinct segments: Cheque Number (typically the first segment), Bank Code and Branch Code (found in the middle segment), and Account Details or Transactional Codes (the final segment). The MICR sequence includes symbols like ⑈ (Transit), ⑆ (On-us), and ⑇ (Amount). Extraction Instructions: Locate the MICR code at the bottom of the cheque, capture it exactly as it appears (including ⑈, ⑆, and ⑇), and format it as a single continuous sequence. Example: ⑈00000155⑈0110001⑆0000107000222153⑈000⑇. Extract the date in the format dd-mm-yyyy (e.g., 22-12-2024). Locate the IBAN number above the account holder's name, starting with PK and ending with numbers (e.g., PK36SCBL0000001123456700). Extract the cheque number from the first segment of the MICR code. Confirm the presence of a stamp and signature on the cheque. Extract the payee name from the 'Pay to' section. Extract both the numeric and written amount. Extract the account holder’s name, typically found near the IBAN number or preprinted on the cheque. Important Notes: Flag the cheque for manual review if any required details (e.g., MICR code, date, IBAN) are missing or unclear. Focus only on the explicitly mentioned details and avoid extracting unrelated information."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Here is a image url of the cheque:\n\nPlease extract the details. format response in json"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": request.image_url
                            }
                        }
                    ]
                }
            ],
            "temperature": 0
        }

        # Make the request to the GPT API
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GPT_API_KEY}",
        }
        gpt_response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            json=payload,
            headers=headers
        )

        if gpt_response.status_code != 200:
            raise HTTPException(
                status_code=gpt_response.status_code,
                detail=f"GPT API error: {gpt_response.text}"
            )

        # Parse the GPT API response
        gpt_data = gpt_response.json()
        choices = gpt_data.get("choices", [])
        if not choices:
            raise HTTPException(
                status_code=500,
                detail="No response from GPT API or invalid response structure."
            )

        # Extract the 'content' field from the GPT response
        assistant_message = choices[0]["message"]["content"]

        # Parse JSON from the extracted content
        try:
            extracted_details = eval(assistant_message.strip("```json").strip())
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Error parsing GPT response: {str(e)}"
            )

        # Return the extracted details
        return extracted_details

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)