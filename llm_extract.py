import base64
import mimetypes
import os
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel

load_dotenv(find_dotenv())


class KMPoint(BaseModel):
    arm: str
    time: float
    event: Literal[0, 1]
    confidence: float


class KMExtraction(BaseModel):
    title: str
    x_axis_label: str
    y_axis_label: str
    arms: list[str]
    rows: list[KMPoint]
    notes: str


def image_to_data_url(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")
    mime_type = mimetypes.guess_type(image_path)[0] or "image/png"
    return f"data:{mime_type};base64,{encoded}"


def extract_km_data(image_path: str) -> KMExtraction:
    from openai import APIConnectionError, AuthenticationError, OpenAI, OpenAIError, RateLimitError

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Create a .env file in the project folder and put your real API key there."
        )

    client = OpenAI()
    image_url = image_to_data_url(image_path)
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    try:
        response = client.responses.parse(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": """
You are analyzing a Kaplan-Meier survival curve.

Identify every treatment group shown in the curve legend or curve labels. The number of groups may be two, three, or more.
Use the exact group names from the image whenever they are readable.
Do not rename groups as "Treatment A", "Treatment B", "Arm A", or "Arm B" unless those exact labels appear in the image.
If a group name is not readable, use a descriptive curve label such as "Blue curve", "Pink curve", or "Dashed curve" and explain this in the notes.

For each visible treatment group, extract approximate event and censoring observations from the Kaplan-Meier curve.
Use the curve color, line style, legend, censor marks, step drops, axes, and any number-at-risk table if present.

Return:
- treatment arm name
- time value
- event indicator, where 1 means event and 0 means censored
- confidence from 0 to 1

Prefer extracting 15 to 30 observations per group when the image supports it. If the curve has only sparse visible information, return fewer observations and explain why.
If exact individual patient data cannot be recovered, estimate from the visible curve and censor marks.
Include the detected number of groups and any uncertainty in the notes.
Do not invent more precision than the figure supports.
""",
                        },
                        {
                            "type": "input_image",
                            "image_url": image_url,
                        },
                    ],
                }
            ],
            text_format=KMExtraction,
        )
    except AuthenticationError as exc:
        raise RuntimeError("The OpenAI API key is invalid. Check the OPENAI_API_KEY value in your .env file.") from exc
    except RateLimitError as exc:
        raise RuntimeError(
            "OpenAI rejected the request because this API key has no remaining quota or billing is not enabled. "
            "Use cached demo mode, add billing/credits to the OpenAI account, or use another valid API key."
        ) from exc
    except APIConnectionError as exc:
        raise RuntimeError("Could not connect to the OpenAI API. Check your internet connection and try again.") from exc
    except OpenAIError as exc:
        raise RuntimeError(f"OpenAI API error: {exc}") from exc

    return response.output_parsed
