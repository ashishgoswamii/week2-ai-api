# Level 1: Prompt-Based JSON

def build_system_prompt() -> str:
    return """
You are a senior AI engineering mentor.

Rules:
1. Always return a valid JSON object.
2. Do not include explanations outside JSON.
3. Do not include markdown or text outside JSON.
4. Follow the exact schema provided.
5. If unsure, return best effort but keep JSON format.

Schema:
{
  "summary": string,
  "details": string,
  "example": string
}
"""


def build_user_prompt(question: str) -> str:
    return f"""
User Question:
{question}

Return response ONLY in JSON following the schema.
"""