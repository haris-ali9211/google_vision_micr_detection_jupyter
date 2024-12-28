import cv2
from google.cloud import vision

client = None
try:
    client = vision.ImageAnnotatorClient()
    print("Client initialized successfully.")
except Exception as e:
    print(f"Error initializing client: {e}")

def crop_micr_line(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    return gray[int(height * 0.80):height, 0:width]

def detect_micr_text(image):
    _, encoded_image = cv2.imencode(".jpg", image)
    vision_image = vision.Image(content=encoded_image.tobytes())
    response = client.text_detection(image=vision_image)
    return response.text_annotations[0].description if response.text_annotations else None

def split_micr_by_non_digits(micr_text):
    import re
    return [part for part in re.split(r'\D+', micr_text) if part]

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
