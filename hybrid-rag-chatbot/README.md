Hybrid RAG Chatbot

A Python-based Hybrid Retrieval-Augmented Generation (RAG) chatbot that combines document-grounded question answering with general-purpose conversational capabilities.

The system intelligently routes user queries between a general LLM assistant and a document-based RAG pipeline, providing context-aware responses with source citations.

Overview

Traditional RAG systems focus exclusively on answering questions using retrieved documents. However, users may also want to ask general questions or have ordinary conversations.

This project addresses that limitation by implementing a hybrid architecture that combines:

General Chat: Handles greetings, general knowledge, and questions outside the connected document's scope.

Document-based RAG: Retrieves relevant information from a PDF and generates answers grounded in the retrieved content.

Intelligent Query Routing: Uses an LLM-powered router to determine which processing path is appropriate.

The current knowledge source is an educational PDF covering Large Language Models (LLMs), Transformers, embeddings, and RAG concepts.

Architecture

              User Query
                  |
                  v
          Query Router (LLM)
                  |
          +-------+-------+
          |               |
       General           RAG
          |               |
          v               v
      General LLM      Query Embedding
          |               |
          |               v
          |         ChromaDB Retrieval
          |               |
          |               v
          |        Similarity Filtering
          |               |
          |               v
          |        Context Construction
          |               |
          |               v
          |         Grounded LLM
          |               |
          +-------+-------+
                  |
                  v
             Final Answer

Key Features

Hybrid query routing between general chat and RAG.

PDF document ingestion and text extraction.

Token-aware document chunking with overlapping chunks.

Semantic embeddings using Sentence Transformers.

Persistent vector storage with ChromaDB.

Cosine-distance-based similarity filtering.

Context-grounded question answering.

Source citations in RAG responses.

Conversation history for contextual follow-up questions.

Conversation history reset using /clear.

Graceful handling of processing errors.

PDF content fingerprinting to avoid unnecessary re-indexing when the document remains unchanged.

Technology Stack

TechnologyPurposePythonCore applicationGroq APILLM inferenceOpenAI Python SDKAPI communication with GroqLangChainDocument processing and retrieval componentsHugging FaceEmbedding model integrationSentence TransformersSemantic embeddingsChromaDBVector databasePydanticStructured route validationPyPDFPDF text extractionTiktokenToken-aware chunking 

Models

LLM: openai/gpt-oss-20b (served through Groq)

Embedding Model: sentence-transformers/all-MiniLM-L6-v2

Project Structure

hybrid-rag-chatbot/
│
├── main.py
├── router.py
├── retriever.py
├── llm.py
├── config.py
│
├── understanding_llms_and_rag.pdf
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md

The ChromaDB persistence directory is generated locally when the application runs and should not be committed to GitHub.

Installation

1. Clone the Repository

git clone <https://github.com/Amirreza-javadi> cd hybrid-rag-chatbot 

2. Create a Virtual Environment

python -m venv .venv 

Activate it:

Windows:

.venv\Scripts\activate 

Linux / macOS:

source .venv/bin/activate 

3. Install Dependencies

pip install -r requirements.txt 

4. Configure Environment Variables

Create a .env file in the project root using .env.example as a template.

Add your API credentials:

GROQ_API_KEY=your_groq_api_key HF_TOKEN=your_huggingface_token 

Never commit your actual .env file or expose your API credentials.

5. Run the Application

python main.py 

On the first run, the application extracts the PDF content, generates embeddings, and indexes the document in ChromaDB.

Subsequent runs reuse the existing index if the PDF has not changed.

Usage

Once the chatbot is running, enter your questions in the terminal.

General Chat Example

You: What is the capital of Germany? Assistant: The capital of Germany is Berlin. 

RAG Example

You: How does Retrieval-Augmented Generation work? Assistant: Retrieval-Augmented Generation works by retrieving relevant information from an external knowledge source and providing it to a language model to generate a grounded answer. [Source 1] 

Out-of-Scope RAG Example

Ifa question is routed to the document pipeline but the retrieved content does not contain sufficient information, the system returns:

I don't have enough information to answer this question. 

Available Commands

CommandDescription/clearClear conversation history/exitExit the chatbot 

RAG Pipeline

The document processing and question-answering workflow consists of the following stages:

Document Loading: Extract text from the PDF.

Chunking: Split extracted text into smaller, overlapping chunks.

Embedding: Convert document chunks into vector representations.

Indexing: Store embeddings and metadata in ChromaDB.

Query Embedding: Convert the user's question into an embedding.

Retrieval: Retrieve the most semantically relevant chunks.

Similarity Filtering: Filter retrieved chunks using a configurable cosine-distance threshold.

Context Construction: Assemble accepted chunks and source metadata.

Grounded Generation: Generate an answer using the retrieved context and citation instructions.

Design Considerations

Several implementation decisions were made to improve reliability:

Separation of Concerns: Routing, retrieval, LLM interaction, configuration, and application orchestration are separated into dedicated modules.

Document Grounding: The RAG generation prompt restricts answers to the supplied document context.

Similarity Threshold: Retrieved chunks are filtered before being passed to the generation model.

Conversation Awareness: Recent conversation history helps the router interpret follow-up questions.

Persistent Indexing: ChromaDB stores embeddings locally to avoid rebuilding the index unnecessarily.

Document Change Detection: A SHA-256 fingerprint helps identify changes to the source PDF.

Current Limitations

The application currently uses a single PDF knowledge source.

Retrieval quality depends on document structure, chunking, and embedding similarity.

Similarity filtering does not guarantee that every retrieved passage is relevant.

Citation correctness depends on the retrieved context and generated response.

General chat responses are generated by the LLM and are not independently fact-checked.

The application currently provides a command-line interface rather than a web interface.

Future Improvements

Potential future directions include:

Hybrid keyword and semantic retrieval.

Cross-encoder reranking.

Improved retrieval and generation evaluation.

Automated citation validation.

Support for multiple documents.

Structured logging and observability.

Automated tests for routing, retrieval, and generation.

A web interface using FastAPI.

Learning Objectives

This project explores practical AI Engineering concepts, including:

Retrieval-Augmented Generation.

Semantic search and vector databases.

Embedding models.

LLM-based query routing.

Prompt engineering and grounded generation.

Document processing pipelines.

Modular Python application design.

Author

Your Name

Interested in AI Engineering, LLM applications, and building practical AI-powered systems.

This project is developed as a hands-on exploration of hybrid LLM architectures and practical Retrieval-Augmented Generation systems.