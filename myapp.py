# import cv2
# import numpy as np
# from google.cloud import vision
# import os
# import re
# from fastapi import FastAPI, File, UploadFile
# from fastapi.responses import JSONResponse
# from starlette.middleware.cors import CORSMiddleware
# from dotenv import load_dotenv
#
# load_dotenv()
#
# # Authenticate the Vision API Client
# google_credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
#
# client = vision.ImageAnnotatorClient()
# app = FastAPI()
#
# # Allow CORS for all origins (optional)
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
#
# def crop_micr_line(image: np.ndarray):
#     """Crops the MICR line from the bottom of the cheque."""
#     if image is None:
#         raise ValueError("Error: Unable to load image.")
#
#     # Convert to grayscale for easier processing
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#
#     # Crop the bottom 15% of the image (MICR region is usually at the bottom)
#     height, width = gray.shape
#     micr_region = gray[int(height * 0.80):height, 0:width]
#
#     return micr_region
#
#
# def detect_micr_text(image: np.ndarray):
#     """Uses Google Vision API to detect text from the MICR line."""
#     _, encoded_image = cv2.imencode(".jpg", image)
#     content = encoded_image.tobytes()
#
#     # Use the Vision API to perform OCR
#     vision_image = vision.Image(content=content)
#     response = client.text_detection(image=vision_image)
#     texts = response.text_annotations
#
#     if not texts:
#         return None
#
#     # Extract all detected text
#     extracted_text = texts[0].description
#     micr_line = extract_micr_line(extracted_text)
#     return micr_line
#
#
# def extract_micr_line(text):
#     """Filter and return only the MICR line from the extracted text."""
#     lines = text.split('\n')
#     for line in lines:
#         if any(char in line for char in "0123456789<>⑈⑆"):  # MICR characters
#             return line.strip()
#     return "No MICR line detected."
#
#
# def split_micr_by_non_digits(micr_text):
#     split_parts = re.split(r'\D+', micr_text)
#     return [part for part in split_parts if part]
#
#
# def extract_micr_details_from_parts(parts, micr_text):
#     if len(parts) < 4:
#         raise ValueError("Insufficient parts in the MICR data.")
#
#     cheque_number = parts[0]
#     bank_branch_code = parts[1]
#     account_number = parts[2]
#     transaction_code = parts[3]
#
#     bank_code = bank_branch_code[:3]
#     branch_code = bank_branch_code[3:]
#
#     document_type = transaction_code[:2]
#     currency_code = transaction_code[-1]
#
#     return {
#         "Micr Text": micr_text,
#         "Cheque Number": cheque_number,
#         "Bank Code": bank_code,
#         "Branch Code": branch_code,
#         "Account Number": account_number,
#         "Document Type": document_type,
#         "Currency Code": currency_code
#     }
#
#
# @app.post("/extract_micr/")
# async def extract_micr(file: UploadFile = File(...)):
#     """Endpoint to process an uploaded cheque image and extract MICR details."""
#     # Read the uploaded file
#     image_data = await file.read()
#     nparr = np.frombuffer(image_data, np.uint8)
#     image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#
#     # Step 1: Crop the MICR line region
#     micr_image = crop_micr_line(image)
#
#     # Step 2: Perform OCR on the cropped MICR line
#     micr_text = detect_micr_text(micr_image)
#
#     # Step 3: Split the MICR text by non-digit characters
#     split_parts = split_micr_by_non_digits(micr_text)
#
#     # Step 4: Extract MICR details from the parts
#     micr_details = extract_micr_details_from_parts(split_parts, micr_text)
#
#     return JSONResponse(content=micr_details)
#
#
# if __name__ == "__main__":
#     import uvicorn
#
#     uvicorn.run(app, host="0.0.0.0", port=8000)


import os
import re
import json
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from google.cloud import vision
import numpy as np
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOllama
from starlette.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()
# Initialize FastAPI app

# -----------------------------------------
# Step 1: Google Vision API Authentication
# -----------------------------------------
google_credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
client = vision.ImageAnnotatorClient()

app = FastAPI(title="Cheque OCR API", description="Extract cheque information from an uploaded image using OCR, MICR extraction, and LLM-based parsing", version="1.0.0")

# Allow CORS for all origins (optional)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------
# Step 2: Preprocess Image to Reduce Noise
# -----------------------------------------
def preprocess_image(image: np.ndarray):
    """Preprocess image to improve OCR results."""
    img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if img is None:
        raise ValueError("Error: Unable to process the image.")
    return img

# -----------------------------------------
# Step 3: OCR Text Detection
# -----------------------------------------
def detect_text(image: np.ndarray):
    """Extract text from image using Google Vision API."""
    _, encoded_image = cv2.imencode(".jpg", image)
    content = encoded_image.tobytes()

    image = vision.Image(content=content)
    response = client.text_detection(image=image)
    texts = response.text_annotations

    if not texts:
        return None

    extracted_text = texts[0].description
    return extracted_text

# -----------------------------------------
# Step 4: MICR Line Extraction
# -----------------------------------------
def extract_micr_line(text: str):
    """Extract the MICR line using regex."""
    micr_pattern = r"⑈\d{5,8}⑈\d{5,8}⑆\d{10,20}⑈\d{2,4}⑈"
    micr_match = re.search(micr_pattern, text)
    if micr_match:
        return micr_match.group()
    else:
        return "No MICR line detected."

# -----------------------------------------
# Step 5: Clean OCR Text for LLM
# -----------------------------------------
def clean_text_for_llm(ocr_text: str):
    """Clean and format the OCR text for better LLM extraction."""
    ignore_keywords = ["bank", "limited", "do not write below this line", "signature", "bearer"]
    lines = ocr_text.split('\n')
    filtered_lines = [line for line in lines if not any(kw.lower() in line.lower() for kw in ignore_keywords)]
    cleaned_text = ' '.join(filtered_lines)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    return cleaned_text

# -----------------------------------------
# Step 6: LLM (ChatOllama) Initialization
# -----------------------------------------
local_llm = 'llama3.1'
llm = ChatOllama(model=local_llm, temperature=0)

# LLM Prompt Template
prompt_template = ChatPromptTemplate.from_template(
    template="""
    You are an intelligent assistant. Extract the following information from the OCR text and format the output in JSON format:
    - Cheque Number
    - Date (e.g., "04-04-2024", formatted as dd-mm-yyyy; the date is usually found near "Date")
    - Payee Name (e.g., "Haris Ali", the recipient of the cheque, found near "Pay")
    - Amount in Words (e.g., "ONE HUNDRED AND TEN THOUSAND", the full text representation of the amount)
    - Amount in Numbers (e.g., "PKR 110,000", the numeric representation of the amount)
    - MICR (e.g., "⑈00000000⑈000000⑆000000000000000000⑈000⑈", a sequence of numeric and special symbols **distinct from account numbers or IBANs**, located at the very bottom of the cheque)

    The MICR field is distinct because:
    1. It is always the last meaningful sequence in the OCR text, usually at the bottom.
    2. It includes special symbols like "⑈", "⑆" interspersed with numbers.
    3. It is **not** the account number, IBAN, or other fields.

    If any field is not present or unclear, return its value as null.

    OCR Text:
    {ocr_text}

    Output the details in JSON format:
    """
)

# -----------------------------------------
# Step 7: Extract Information Using LLM
# -----------------------------------------
def extract_information_with_llm(ocr_text: str):
    """Format the prompt and send it to the LLM for extraction."""
    prompt = prompt_template.format_prompt(ocr_text=ocr_text)
    messages = prompt.messages
    response = llm(messages)
    response_content = response.content

    try:
        json_block = response_content[response_content.find("{"):response_content.rfind("}") + 1]
        extracted_data = json.loads(json_block)
        return extracted_data
    except json.JSONDecodeError:
        return {"error": "Failed to parse JSON from LLM response."}



def split_micr_by_non_digits(micr_text):
    split_parts = re.split(r'\D+', micr_text)  # Split MICR by non-digit characters
    split_parts = [part for part in split_parts if part]  # Remove empty strings
    return split_parts

def extract_micr_details_from_parts(parts):
    if len(parts) < 4:
        raise ValueError("Insufficient parts in the MICR data.")

    cheque_number = parts[0]  # First part
    bank_branch_code = parts[1]  # Second part
    account_number = parts[2]  # Third part
    transaction_code = parts[3]  # Fourth part

    bank_code = bank_branch_code[:3]  # First 3 digits
    branch_code = bank_branch_code[3:]  # Last 4 digits

    document_type = transaction_code[:2]  # First 2 digits
    currency_code = transaction_code[-1]  # Last digit

    return {
        "Cheque Book Number": cheque_number,
        "Bank Code": bank_code,
        "Branch Code": branch_code,
        "Account Number": account_number,
        "Document Type": document_type,
        "Currency Code": currency_code
    }


# -----------------------------------------
# Step 8: Full Process Pipeline
# -----------------------------------------
def process_cheque(image: np.ndarray):
    """Full process pipeline for cheque OCR, MICR extraction, and LLM response."""
    try:
        preprocessed_image = preprocess_image(image)
        ocr_text = detect_text(preprocessed_image)
        if ocr_text is None:
            return {"error": "No OCR text extracted."}

        micr_line = extract_micr_line(ocr_text)
        cleaned_text = clean_text_for_llm(ocr_text)
        extracted_data = extract_information_with_llm(cleaned_text)

        # Add MICR line to the final extracted data
        # extracted_data['MICR'] = micr_line
        return extracted_data
    except Exception as e:
        return {"error": str(e)}

# -----------------------------------------
# Step 9: FastAPI Endpoints
# -----------------------------------------

class OCRResponse(BaseModel):
    cheque_number: str = None
    date: str = None
    payee_name: str = None
    amount_in_words: str = None
    amount_in_numbers: str = None
    micr: str = None
    micrDetails: dict = None

@app.post("/process-cheque", response_model=OCRResponse)
async def process_cheque_endpoint(file: UploadFile = File(...)):
    try:
        if not file.filename.endswith(('.jpg', '.jpeg', '.png')):
            raise HTTPException(status_code=400, detail="Only .jpg, .jpeg, .png files are supported.")

        image_bytes = await file.read()
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file.")

        extracted_data = process_cheque(image)

        try:
            micr_parts = split_micr_by_non_digits(extracted_data['MICR'])
            micr_details = extract_micr_details_from_parts(micr_parts)
            extracted_data['micrDetails'] = micr_details
        except Exception as e:
            extracted_data['micrDetails'] = {}

        if 'error' in extracted_data:
            raise HTTPException(status_code=500, detail=extracted_data['error'])

        return JSONResponse(content=extracted_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
