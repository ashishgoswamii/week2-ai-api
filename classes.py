from pydantic import BaseModel, Field, field_validator

class AskRequest(BaseModel):
    question: str = Field(
        max_length=500,
        description="The question to ask the AI model"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned_value = value.strip()

        if len(cleaned_value) < 5:
            raise ValueError("Question must be at least 10 characters long.")

        return cleaned_value


class AskResponse(BaseModel):
    request_id: str
    question: str
    answer: AIAnswer

class AIAnswer(BaseModel):
    summary: str
    details: str
    example: str

class ErrorResponse(BaseModel):
    detail: str