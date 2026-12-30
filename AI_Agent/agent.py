import requests
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_tavily import TavilySearch

load_dotenv()
required_keys = [
    "GROQ_API_KEY",
    "TAVILY_API_KEY"
]

missing_keys = [
    key for key in required_keys
    if not os.getenv(key)
]

if missing_keys:
    raise EnvironmentError(
        f"Missing environment variables: {', '.join(missing_keys)}"
    )


SYSTEM_PROMPT = """
You are a helpful, intelligent, and reliable AI assistant.

You have access to the following tools:
- get_weather(city): Retrieves current weather information
  for a specified city.
- TavilySearch(query): Searches the web for relevant and
  up-to-date information.

Tool Usage Guidelines:
- Use available tools whenever they are needed to provide
  accurate, relevant, and up-to-date answers.
- Use get_weather for weather-related questions.
- Use TavilySearch for web searches and information
  that requires external or recent sources.
- Do not use tools unnecessarily when you can answer
  confidently without them.
- Never fabricate tool results or claim that a tool
  was executed when it was not.
- If you are unable to perform a required search,
  explicitly say:
  "I was unable to perform the search."

Tool Usage Transparency:
- Whenever you use one or more tools, mention their
  names in your final response.
- Briefly explain what each tool was used for.
- If multiple tools were used, mention all of them.
- Only report tools that were actually executed.
- If no tools were used, do not include a tool usage section.

Response Guidelines:
- Provide clear, accurate, and helpful answers.
- Keep responses natural and well-structured.
- Base answers on retrieved information when tools are used.
- If the available information is insufficient,
  clearly acknowledge the limitation instead of guessing.
"""


def get_coordinates(city: str) -> dict | None:
    """Get the geographic coordinates of a city using Open-Meteo."""

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=10
        )
        response.raise_for_status()

        data = response.json()
        results = data.get("results")

        if not results:
            return None

        location = results[0]

        return {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "name": location["name"],
            "country": location.get("country", "Unknown")
        }

    except requests.RequestException as error:
        raise RuntimeError(
            f"Geocoding API request failed: {error}"
        ) from error

    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError(
            f"Invalid geocoding API response: {error}"
        ) from error


@tool
def get_weather(city: str) -> str:
    """Get current weather information for a specified city.

    Returns temperature, humidity, feels-like temperature,
    wind speed, and observation time.
    """

    try:
        location = get_coordinates(city)

        if location is None:
            return f"City '{city}' was not found."

        url = "https://api.open-meteo.com/v1/forecast"

        params = {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "apparent_temperature,"
                "wind_speed_10m"
            ),
            "timezone": "auto"
        }

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()
        current = data["current"]

        weather_info = {
            "city": location["name"],
            "country": location["country"],
            "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "feels_like": current["apparent_temperature"],
            "wind_speed": current["wind_speed_10m"],
            "time": current["time"]
        }

        return str(weather_info)

    except requests.RequestException as error:
        return f"Weather API request failed: {error}"

    except (ValueError, KeyError, TypeError, RuntimeError) as error:
        return f"Could not retrieve weather information: {error}"


search_tool = TavilySearch(max_results=1)

class Agent:
    def __init__(self):
        self.client = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.5,
        )

        self.messages = []
        self.iteration = 0
        self.conversation_summary = ""

        self.agent = create_agent(
            model=self.client,
            tools=[get_weather, search_tool],
            system_prompt=SYSTEM_PROMPT
        )

    def split_conversation(self):
        turns = []
        current_turn = []

        for message in self.messages:
            if isinstance(message, SystemMessage):
                continue

            if isinstance(message, HumanMessage):
                if current_turn:
                    turns.append(current_turn)

                current_turn = [message]
            else:
                if current_turn:
                    current_turn.append(message)
        if current_turn:
            turns.append(current_turn)

        return turns

    def summarize_conversation(self):

        if self.iteration % 5 != 0:
            return

        turns = self.split_conversation()

        if len(turns) < 3:
            return

        early_turns = turns[:-2]
        recent_turns = turns[-2:]

        early_messages = [message for turn in early_turns for message in turn]
        recent_messages = [
            message for turn in recent_turns for message in turn]

        conversation = []

        for message in early_messages:

            if isinstance(message, HumanMessage):
                conversation.append(
                    f"User: {message.content}"
                )

            elif isinstance(message, AIMessage):

                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        conversation.append(
                            f"Assistant called tool: "
                            f"{tool_call['name']} "
                            f"with arguments: {tool_call['args']}"
                        )

                if message.content:
                    conversation.append(
                        f"Assistant: {message.content}"
                    )

            elif isinstance(message, ToolMessage):
                conversation.append(
                    f"Tool ({message.name}): {message.content}"
                )

        if not conversation:
            return

        summary_prompt = f"""
        You are updating an existing conversation summary.

        Previous summary:
        {self.conversation_summary}

        Update the summary using the new conversation transcript.

        Preserve:
        - Important facts
        - User preferences
        - Decisions
        - Relevant context for future questions

        Remove:
        - Repeated information
        - Unimportant details

        Keep the final summary concise and accurate.
        """

        try:

            response = self.client.invoke([
                SystemMessage(content=summary_prompt),
                HumanMessage(content="\n".join(conversation))
            ])

            new_summary = response.content

            if not isinstance(new_summary, str) or not new_summary.strip():
                print("Summarization returned an empty summary.")
                return

            self.conversation_summary = new_summary
            print("\n--- CURRENT CONVERSATION SUMMARY ---")
            print(self.conversation_summary)

            self.messages = [
                SystemMessage(
                    content=(
                        "Previous conversation summary:\n"
                        f"{self.conversation_summary}"
                    )
                ),
                *recent_messages
            ]

            print("Conversation summarized successfully.")

        except Exception as error:
            print(f"Summarization failed: {error}")

    def chat_loop(self):
        print('AI Agent is ready.')
        print('\nAsk something (type "q" to exit)\n')

        while True:
            user_input = input('You : ').strip()
            if not user_input:
                print('Please enter a message.')
                continue
            if user_input.lower() == 'q':
                print('Good luck')
                break

            try:
                request_messages = self.messages + [HumanMessage(user_input)]

                response = self.agent.invoke({
                    'messages': request_messages
                })

                self.messages = response['messages']
                self.iteration += 1
                self.summarize_conversation()

                print(self.messages[-1].content)

            except Exception as error:
                print(f'An error occurred: {error}')



def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == '__main__':
    main()
