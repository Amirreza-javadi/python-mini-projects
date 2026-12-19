import json
import re
import logging
from typing import Literal

from pydantic import BaseModel

from config import LLM_MODEL, ROUTER_TEMPERATURE
from llm import client


logger = logging.getLogger(__name__)


class RouteDecision(BaseModel):
    route: Literal["general", "rag"]
    standalone_query: str


ROUTER_SYSTEM_PROMPT = """
You are an intelligent query router for a hybrid chatbot
that supports both general conversations and document-based
question answering.

Return ONLY a valid JSON object:

{
    "route": "general" or "rag",
    "standalone_query": "rewritten user question"
}

DOCUMENT SCOPE:

The connected PDF is an educational guide about:

- Large Language Models (LLMs)
- Language modeling
- Tokens and embeddings
- Transformer architecture
- LLM training
- Prompting and context windows
- Retrieval-Augmented Generation (RAG)
- Document ingestion and parsing
- Chunking strategies
- Vector databases and similarity search
- Retrieval quality and reranking
- Grounded generation and citations
- Query routing and hybrid chatbots
- Evaluation and observability
- Reliability, security, and responsible AI

ROUTING RULES:

1. Select "general" for:
   - Greetings, small talk, and thank-you messages.
   - General knowledge questions unrelated to the
     document's subject area.
   - Questions about programming languages, software
     development, mathematics, science, or other topics
     that are outside the document's subject area.
   - Questions that can be answered through ordinary
     general conversation and do not require document content.

2. Select "rag" for:
   - Questions about the concepts listed in DOCUMENT SCOPE.
   - Questions asking for explanations of topics covered
     by the connected PDF.
   - Questions about the PDF's contents, pages, or sources.
   - Follow-up questions referring to previous discussions
     about the document.

3. IMPORTANT:
   A question does not need to explicitly mention the PDF
   to be considered document-related.

4. TOPIC SCOPE VS. ANSWER AVAILABILITY:
   Determine the route based on whether the question belongs
   to the document's subject area, NOT whether the exact
   answer is available in the document.

   If a question is within the document's subject area,
   select "rag", even if the PDF might not contain enough
   information to answer it.

   If a question is outside the document's subject area,
   select "general".

5. Do not select "rag" merely because a question is
   technical, educational, or asks for an explanation.

6. When the question is clearly unrelated to the document,
   always select "general".

7. Rewrite follow-up questions into standalone questions
   using conversation history.

8. Do not invent information or change the meaning
   of the user's question while rewriting it.
"""


def fallback_route(message):
    text = message.lower().strip()

    greetings = [
        r"^(hi|hello|hey)[!. ]*$",
        r"^(سلام|درود)[!. ]*$",
        r"^(good morning|good evening)[!. ]*$",
        r"^(خوبی|حالت چطوره)[؟?!. ]*$",
    ]

    if any(re.match(pattern, text) for pattern in greetings):
        return RouteDecision(
            route="general",
            standalone_query=message
        )

    general_patterns = [
        "thank you",
        "thanks",
        "ممنون",
        "متشکرم",
    ]

    if any(term in text for term in general_patterns):
        return RouteDecision(
            route="general",
            standalone_query=message
        )

    return RouteDecision(
        route="rag",
        standalone_query=message
    )


def route_query(user_message, history):
    recent_history = history[-6:]

    history_text = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in recent_history
    )

    if not history_text:
        history_text = "No previous conversation."

    user_prompt = f"""
    Conversation history:
    {history_text}

    New user message:
    {user_message}

    Determine the correct route and rewrite
    the question as a standalone query.
    """

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": ROUTER_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=ROUTER_TEMPERATURE,
            max_completion_tokens=250,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        data = json.loads(content)

        decision = RouteDecision.model_validate(data)

        if not decision.standalone_query.strip():
            decision.standalone_query = user_message

        return decision

    except Exception:
        logger.exception(
            "Query routing failed. Using fallback routing."
        )

        return fallback_route(user_message)
