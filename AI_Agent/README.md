AI Agent

A tool-using AI Agent built with Python, LangChain, and Groq. It can answer user questions, search the web, retrieve real-time weather information, and maintain conversation context through automatic conversation summarization.

Overview

AI_Agent is a command-line AI Agent designed to demonstrate practical AI Engineering concepts, including tool integration, agent orchestration, external API communication, and conversation memory management.

The agent uses a Groq-hosted language model and can dynamically interact with external tools based on the user's requests.

Instead of relying exclusively on the language model's internal knowledge, it can retrieve external information when necessary.

Key Features

AI Agent: Built with LangChain's create_agent.

LLM Integration: Powered by Groq using the openai/gpt-oss-20b model.

Web Search: Uses Tavily Search to retrieve relevant online information.

Weather Information: Retrieves weather data using Open-Meteo APIs.

Tool Calling: Allows the agent to select and use tools based on user requests.

Conversation Summarization: Automatically summarizes older conversation turns to preserve relevant context and reduce conversation history.

Environment Configuration: Uses environment variables to manage API credentials securely.

Error Handling: Handles API and request-related errors.

Tech Stack

TechnologyPurposePythonCore programming languageLangChainAgent orchestrationGroqLLM providerGPT-OSS-20BLanguage modelTavilyWeb searchOpen-MeteoWeather and geocoding APIsRequestsHTTP communicationPython-dotenvEnvironment variable management 

Project Structure

AI_Agent/ 
│ 
├── main.py 
├── requirements.txt 
├── .env.example 
├── .gitignore 
└── README.md 

Installation

1. Clone the repository

git clone <https://github.com/Amirreza-javadi/python-mini-projects> cd python-mini-project/AI_Agent 

2. Create a virtual environment

python -m venv venv 

Activate the environment:

Windows:

venv\Scripts\activate 

Linux / macOS:

source venv/bin/activate 

3. Install dependencies

pip install -r requirements.txt 

4. Configure environment variables

Create a .env file in the project root directory using .env.example as a template.

Add your API credentials:

GROQ_API_KEY=your_groq_api_key
 TAVILY_API_KEY=your_tavily_api_key 

You need API credentials from:

Groq

Tavily

5. Run the application

python AI_agent/agent.py

Available Tools

1. Web Search

The agent uses Tavily Search to retrieve relevant information from the web and answer questions that require external or up-to-date information.

2. Weather Tool

The weather tool uses Open-Meteo APIs to:

Find geographical coordinates for a city.

Retrieve current weather information.

Provide relevant weather details to the agent.

3. Conversation Summarization

To manage long conversations, the agent periodically summarizes older conversation turns while retaining the most recent interactions.

The summarization process helps:

Preserve important user information and preferences.

Retain relevant conversation context.

Reduce the amount of historical messages sent to the model.

Maintain continuity across longer interactions.

Example Usage

Start the application:

AI Agent is ready. Ask something (type "q" to exit) 

Example questions:

General Knowledge

Explain how Python decorators work. 

Weather Information

What is the current weather in Berlin? 

Web Search

Search for recent developments in AI Engineering. 

Conversation Context

What programming language am I using in this project? 

Exit the application:

q 

Security

Store API credentials in environment variables.

Never commit your actual .env file.

Keep sensitive credentials out of source code and public repositories.

Future Improvements

Potential improvements include:

Persistent conversation memory.

More specialized tools and integrations.

Improved context management.

More advanced agent workflows.

Expanded automated testing.

Author

Amirreza Javadi

Built as part of my Python Mini Projects series, with a focus on practical AI Engineering and building useful AI-powered systems.