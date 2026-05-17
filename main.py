import logging
import uuid

from fastapi import FastAPI, HTTPException, Request

from classes import AIAnswer, AskRequest, AskResponse, ErrorResponse
from ai_service import AIServiceError, ask_ai_model
from rag_service import ask_with_rag


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger(__name__)


app = FastAPI(
    title="AI Engineer Journey API",
    description="A backend API for learning AI engineering concepts",
    version="1.0.0",
    # docs_url = None
)



#Endpoints
@app.post("/ask", response_model=AskResponse, 
        responses=
            {
            500: {
                    "model": ErrorResponse,
                    "description": "AI service error"
            }
        }
)
async def ask_ai(request_body: AskRequest, request: Request):
    request_id = request.state.request_id
    try:

        ai_output = ask_ai_model(
            question=request_body.question,
            request_id=request_id
        )


        return AskResponse(
            request_id=request_id,
            question=request_body.question,
            answer=AIAnswer(**ai_output)
        )


    
    except AIServiceError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.post("/ask-rag")
def ask_rag(request_body: AskRequest, request: Request):
    request_id = request.state.request_id

    answer = ask_with_rag(
        question=request_body.question,
        request_id=request_id
    )

    return {
        "request_id": request_id,
        "question": request_body.question,
        "answer": answer
    }


#Middleware
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())

    request.state.request_id = request_id

    logger.info(
        "Request started. request_id=%s method=%s path=%s",
        request_id,
        request.method,
        request.url.path
    )

    response = await call_next(request)

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "Request completed. request_id=%s status_code=%s",
        request_id,
        response.status_code
    )

    return response


#Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "AI API is running"
    }

