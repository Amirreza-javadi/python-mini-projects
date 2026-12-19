from config import (
    PDF_FILE,
    MAX_HISTORY_MESSAGES,
    RAG_DISTANCE_THRESHOLD,
    validate_config
)

from llm import general_chat, rag_response
from retriever import DocumentRetriever
from router import route_query


INSUFFICIENT_INFO = (
    "I don't have enough information to answer this question."
)


def build_context(retrieved_chunks):

    context_parts = []
    accepted_chunks = []

    for document, distance in retrieved_chunks:

        # Lower cosine distance means higher similarity.
        if distance > RAG_DISTANCE_THRESHOLD:
            continue

        accepted_chunks.append(
            (document, distance)
        )

        source_number = len(accepted_chunks)

        context_parts.append(
            f"""
[Source {source_number}]
File: {document.metadata.get('source', 'Unknown')}
Page: {document.metadata.get('page', 'Unknown')}
Distance: {distance:.4f}

Content:
{document.page_content}
"""
        )

    context = "\n\n---\n\n".join(context_parts)

    return context, accepted_chunks


def run_chatbot():

    validate_config()

    print("Initializing chatbot...")

    retriever = DocumentRetriever()

    indexed_count = retriever.index_pdf(PDF_FILE)

    if indexed_count:
        print(
            f"Indexed {indexed_count} new chunks."
        )
    else:
        print("PDF is already indexed and unchanged.")

    print("\nChatbot is ready!")
    print("Type /exit to quit.")
    print("Type /clear to clear conversation history.")

    history = []

    while True:

        try:
            user_input = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {
            "/exit", "exit", "quit", "q"
        }:

            print("Goodbye!")
            break

        if user_input.lower() == "/clear":

            history.clear()

            print("Conversation history cleared.")
            continue

        try:

            # Step 1: Route the query.
            decision = route_query(
                user_input,
                history
            )

            # Step 2: General Chat.
            if decision.route == "general":

                answer = general_chat(
                    user_input,
                    history
                )

            # Step 3: RAG.
            else:

                retrieved_chunks = retriever.retrieve(
                    decision.standalone_query
                )

                context, accepted_chunks = build_context(
                    retrieved_chunks
                )

                if not accepted_chunks:

                    answer = INSUFFICIENT_INFO

                else:

                    answer = rag_response(
                        decision.standalone_query,
                        context
                    )

            # Step 4: Display response.
            print(f"\nAssistant: {answer}")

            # Step 5: Update conversation history.
            history.append({
                "role": "user",
                "content": user_input
            })

            history.append({
                "role": "assistant",
                "content": answer
            })

            history = history[-MAX_HISTORY_MESSAGES:]

        except Exception as error:

            print(
                "\nAn error occurred while processing "
                f"your message: {error}"
            )


if __name__ == "__main__":
    run_chatbot()
