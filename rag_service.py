from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ai_service import client, AIServiceError


documents = [
    "Employees are entitled to 20 days of paid leave annually.",
    "Work from home is allowed up to 3 days per week.",
    "Health insurance covers hospitalization and OPD expenses.",
    "Employees should submit leave requests at least 2 days in advance."
]

# Convert text → embeddings
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)


def retrieve_docs(query: str, top_k: int = 2):
    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(query_vector, doc_vectors)[0]

    top_indices = similarities.argsort()[-top_k:][::-1]

    return [documents[i] for i in top_indices]


def build_rag_prompt(question: str, context: list[str]) -> str:
    joined_context = "\n".join(context)

    return f"""
Context:
{joined_context}

Question:
{question}

If answer is not in context, say "I don't know based on the provided data".
"""



def ask_with_rag(question: str, request_id: str) -> str:
    try:
        context = retrieve_docs(question)
        prompt = build_rag_prompt(question, context)

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": """You answer questions using only the provided context. 
                If the answer is not in the context, say 'I don't know based on the provided data.'"""},
                {"role": "user", "content": prompt}
            ]
        )

        return response.choices[0].message.content

    except Exception as e:
        raise AIServiceError("RAG processing failed") from e
    
