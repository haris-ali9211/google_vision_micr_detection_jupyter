import requests
from fastapi import HTTPException

from app.config import settings


async def process_cheque_gpt(image_url):
    payload = {
        "model": settings.GPT_MODEL,
        "messages": [
            {
                "role": "system",
                "content": settings.GPT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": settings.GPT_USER_PROMPT,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"{image_url}"
                        }
                    }
                ]
            }
        ],
        "temperature": int(settings.GPT_TEMPERATURE),
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.GPT_API_KEY}",
    }
    gpt_response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        json=payload,
        headers=headers
    )

    if gpt_response.status_code != 200:
        raise Exception(f"GPT API error: {gpt_response.text}")

    gpt_data = gpt_response.json()
    choices = gpt_data.get("choices", [])
    if not choices:
        raise HTTPException(
            status_code=500,
            detail="No response from GPT API or invalid response structure."
        )

    assistant_message = choices[0]["message"]["content"]

    extracted_details = eval(assistant_message.strip("```json").strip())

    return extracted_details
