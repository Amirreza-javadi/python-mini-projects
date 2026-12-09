from dotenv import load_dotenv
from openai import OpenAI, APIError
import os

load_dotenv()


class Analyzer:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY was not found in .env file")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        self.messages = [
            {
                "role": "system",
                "content": (
                    "Classify the sentiment of the given text as "
                    "positive, negative, or neutral. "
                    "Return only the sentiment label."
                    "If  the input you received was empty, write 'Please enter a value.'"
                )
            },
            {
                "role": "user",
                "content": "I absolutely loved this restaurant!"
            },
            {
                "role": "assistant",
                "content": "positive"
            }
        ]

    def sentiment_analysis(self, text):
        self.messages.append({
            'role': 'user',
            'content': text
        })

        try:
            response = self.client.chat.completions.create(
                model="openai/gpt-oss-20b",
                temperature=0.1,
                messages=self.messages
            )

            return response.choices[0].message.content.strip()

        except APIError as error:
            return f"API Error: {error}"

    def chat(self):
        print("Sentiment Analyzer\n")
    
        user_input = input("Enter text: ").strip()
                
        result = self.sentiment_analysis(user_input)
        print(f"Sentiment: {result}\n")


def main():
    analyzer = Analyzer()
    analyzer.chat()


if __name__ == "__main__":
    main()
