AI Chatbot with Context Management
(The numbers used in the project are fully adjustable.)
A command-line AI chatbot built with Python and Groq API. It supports streaming responses, conversation history, automatic message summarization, and token usage tracking.

Features

AI-Powered Conversations: Interact with an LLM through the Groq API.

Streaming Responses: Receive responses in real time.

Conversation History: Maintain context throughout conversations.

Automatic Summarization: Summarize older messages to manage conversation context.

Token Tracking: Monitor input, output, and total token usage.

Prompt Length Limiting: Restrict the maximum length of user prompts.

Usage Report: Display token consumption and estimated API costs.

Technologies Used

Python

OpenAI Python SDK

Groq API

tiktoken

python-dotenv

Project Structure

AI-Chatbot/ │
 ├── ai_chatbot.py
 ├── requirements.txt
 ├── .env.example
 ├── .gitignore 
 └── README.md 

Installation

Clone the repository:

git clone <https://github.com/Amirreza-javadi> 

Navigate to the project directory:

cd AI-Chatbot 

Install dependencies:

pip install -r requirements.txt 

Environment Variables

Create a .env file in the project directory and add your Groq API key:

GROQ_API_KEY=your_groq_api_key_here 
HF_TOKEN = your_hf_token_here

You can use .env.example as a reference.

Usage

Run the chatbot:

python ai_chatbot.py 

Start chatting with the AI assistant.

Type q to exit the application.

How It Works

The chatbot sends user messages to an LLM using the Groq API.

It maintains conversation history and periodically summarizes older messages to help manage context.

Responses are streamed to the terminal, while token usage is tracked throughout the session.

Future Improvements

Persistent conversation storage

More advanced context management

Configurable token limits

Improved cost tracking

Author: Amirreza Javadi
