from dotenv import load_dotenv
from pathlib import Path
import os
import json
import pandas as pd

from pydantic import BaseModel, Field, field_validator, ValidationError

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser


# Load .env file
load_dotenv(dotenv_path=Path(__file__).parent / ".env")


# =========================
# 1. Pydantic schema
# =========================

class CustomerFeedback(BaseModel):
    customer_name: str = Field(..., description="Name of the customer")
    product_name: str = Field(..., description="Name of the product or service")
    sentiment: str = Field(..., description="Customer sentiment: positive, negative, or neutral")
    main_issue: str = Field(..., description="Main problem or topic mentioned by the customer")
    urgency_level: str = Field(..., description="Urgency level: low, medium, or high")
    keywords: list[str] = Field(..., description="Important keywords from the feedback")

    @field_validator("sentiment")
    @classmethod
    def validate_sentiment(cls, value):
        allowed_values = ["positive", "negative", "neutral"]
        value = value.lower()

        if value not in allowed_values:
            raise ValueError("sentiment must be positive, negative, or neutral")

        return value

    @field_validator("urgency_level")
    @classmethod
    def validate_urgency(cls, value):
        allowed_values = ["low", "medium", "high"]
        value = value.lower()

        if value not in allowed_values:
            raise ValueError("urgency_level must be low, medium, or high")

        return value

    @field_validator("keywords")
    @classmethod
    def validate_keywords(cls, value):
        if len(value) == 0:
            raise ValueError("keywords must contain at least one keyword")

        return value


# =========================
# 2. JsonOutputParser
# =========================

parser = JsonOutputParser(pydantic_object=CustomerFeedback)


# =========================
# 3. Groq model
# =========================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


# =========================
# 4. Prompt template
# =========================

prompt = PromptTemplate(
    template="""
Extract structured customer feedback information from the raw text.

Required fields:
- customer_name
- product_name
- sentiment
- main_issue
- urgency_level
- keywords

Rules:
- sentiment must be one of: positive, negative, neutral
- urgency_level must be one of: low, medium, high
- keywords must be a list of strings
- Return only valid JSON
- Do not add explanations

JSON schema instructions:
{format_instructions}

Raw customer feedback:
{feedback_text}
""",
    input_variables=["feedback_text"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)


# =========================
# 5. Example unstructured feedbacks
# =========================

feedbacks = [
    """
    My name is Sarah. I bought the SmartFit Watch last week.
    The battery is terrible and only lasts a few hours.
    I need a solution quickly because I use it for work every day.
    """,

    """
    This is John. I recently subscribed to CloudBox Pro.
    The service is good overall, but the upload speed is sometimes slow.
    It is not urgent, but I hope it improves.
    """,

    """
    Hi, I am Maria. I ordered the EcoClean Vacuum.
    I am very happy with it. It works well, is quiet, and saves me a lot of time.
    """
]


# =========================
# 6. Extraction function
# =========================

def extract_feedback_data(feedback_text):
    formatted_prompt = prompt.format(feedback_text=feedback_text)

    response = llm.invoke(formatted_prompt)

    parsed_json = parser.parse(response.content)

    validated_data = CustomerFeedback.model_validate(parsed_json)

    return validated_data.model_dump()


# =========================
# 7. Process batch
# =========================

structured_feedbacks = []
invalid_feedbacks = []

for index, feedback in enumerate(feedbacks, start=1):
    try:
        data = extract_feedback_data(feedback)
        structured_feedbacks.append(data)

        print(f"\nFeedback {index} extracted data:")
        print(data)

    except ValidationError as error:
        invalid_feedbacks.append({
            "feedback_index": index,
            "error": str(error),
            "feedback_text": feedback
        })

        print(f"\nFeedback {index} failed validation:")
        print(error)


# =========================
# 8. Save as JSON
# =========================

with open("customer_feedback_output.json", "w", encoding="utf-8") as file:
    json.dump(structured_feedbacks, file, indent=4, ensure_ascii=False)


# =========================
# 9. Save as CSV
# =========================

df = pd.DataFrame(structured_feedbacks)
df.to_csv("customer_feedback_output.csv", index=False, encoding="utf-8")


# =========================
# 10. Save invalid entries
# =========================

if invalid_feedbacks:
    with open("invalid_feedbacks.json", "w", encoding="utf-8") as file:
        json.dump(invalid_feedbacks, file, indent=4, ensure_ascii=False)


print("\nExtraction completed.")
print("Valid data saved to customer_feedback_output.json and customer_feedback_output.csv.")