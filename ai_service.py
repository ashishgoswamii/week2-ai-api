#LLM
import logging

from dotenv import load_dotenv
from openai import AsyncOpenAI,OpenAIError

from config import settings
from prompts import build_system_prompt, build_user_prompt


logger = logging.getLogger(__name__)

client = AsyncOpenAI(api_key=settings.openai_api_key)

async def ask_ai_model(question: str,request_id: str) -> str:
    try:

        logger.info("Calling OpenAI API. request_id=%s", request_id)

        tools=[
            {
                "type": "function",
                "function": {
                    "name": "generate_answer",
                    "description": "Generate structured AI response",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string"},
                            "details": {"type": "string"},
                            "example": {"type": "string"}
                        },
                        "required": ["summary", "details", "example"]
                    }
                }   
            }
        ]

        response = await client.chat.completions.create(

            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    # Level 1: Prompt-Based JSON (Basic, but often fails)
                    "content": build_system_prompt()
                },
                {
                    "role": "user",
                    "content": build_user_prompt(question)
                }
            ],

            temperature=settings.openai_temperature,
            max_tokens=settings.openai_max_tokens,

            # Level 2: Response Format (Better, but still limited)
            response_format={"type": "json_object"},


            #Level 3: Tool / Function Calling (Industry used; decision + structure engine)
            tools=tools,
            tool_choice="auto"


        )

        answer = response.choices[0].message.content
        # If tool call
        # tool_call = response.choices[0].message.tool_calls[0]
        # arguments = tool_call.function.arguments
        # parsed_output = json.loads(arguments)


        if not answer:
            raise AIServiceError("AI model returned an empty response.")

        logger.info("OpenAI API call completed. request_id=%s", request_id)

        return answer


    except OpenAIError as error:
        logger.exception("OpenAI API error occurred. request_id=%s", request_id)
        raise AIServiceError("The AI service is currently unavailable. Please try again later.") from error

    except Exception as error:
        logger.exception("Unexpected error occurred in AI service. request_id=%s", request_id)
        raise AIServiceError("Something went wrong while processing the AI request.") from error





class AIServiceError(Exception):
    pass
