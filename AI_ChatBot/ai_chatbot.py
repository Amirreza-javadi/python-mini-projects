import os

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

MODEL = "openai/gpt-oss-20b"
MAX_PROMPT_TOKENS = 15
MAX_SESSION_TOKENS = 10_000
SUMMARY_INTERVAL = 5
RECENT_MESSAGES = 4


class ChatBot:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY was not found in the environment.")

        self.llm = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        self.system_message = {
            "role": "system",
            "content": (
                'You are a helpful assistant. Your name is "Ai_bot". '
                "Give short and helpful answers."
            )
        }

        self.messages = [self.system_message]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

        self.encoding = tiktoken.get_encoding("cl100k_base")

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]

        other_messages = [m for m in self.messages if m["role"] != "system"]

        early_messages = other_messages[:-4]
        last_messages = other_messages[-4:]

        if not early_messages:
            return

        try:
            response = self.llm.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Summarize these messages concisely, "
                            "keeping key facts and decisions. "
                            "Include the previous summary if provided."
                        )
                    },
                    *early_messages
                ]
            )

            summarized_message = {
                "role": "system",
                "content": (
                    "Conversation summary:\n"
                    f"{response.choices[0].message.content}"
                )
            }

            self.messages = [self.system_message,
                             summarized_message, *last_messages]
            print("Summarization was successful.")

        except Exception as error:
            print(f"Summarization error: {error}")

    def bot(self, message):
        self.messages.append({
            "role": "user",
            "content": message
        })

        try:
            response = self.llm.chat.completions.create(
                model=MODEL,
                messages=self.messages,
                stream=True,
                stream_options={"include_usage": True}
            )
            response_text = ""
            for chunk in response:
                if chunk.choices:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        print(delta, end="", flush=True)
                        response_text += delta

                if chunk.usage:
                    self.total_tokens += chunk.usage.total_tokens
                    self.input_tokens += chunk.usage.prompt_tokens
                    self.output_tokens += chunk.usage.completion_tokens

            print("\n")

            self.messages.append({
                "role": "assistant",
                "content": response_text
            })

            self.summarize_messages()

            return response_text

        except Exception as error:
            self.messages.pop()
            print(f"\nAPI Error: {error}")
            return None

    def chat(self):
        while True:
            self.iteration += 1
            user_input = input(
                "Ask something (type 'q' to terminate): ").strip()

            if user_input.lower() == "q":
                print("*" * 30)
                print("Good luck!")
                break

            if not user_input:
                print("Please enter a message.")
                continue

            token_count = len(self.encoding.encode(user_input))

            print(f"Tokens: {token_count}")

            if token_count > MAX_PROMPT_TOKENS:
                print(
                    "Your prompt exceeded the limit. "
                    "Try a shorter one, please."
                )
                continue

            if self.total_tokens >= MAX_SESSION_TOKENS:
                print(
                    "You have reached the maximum token limit "
                    "for this session."
                )
                break

            self.bot(user_input)

    def report(self):
        # if you need previous questions and answers
        # for message in self.messages:
        #     print(message)
        print("-" * 30)
        print(f"Total tokens consumed: {self.total_tokens}")
        print("-" * 30)
        print(f"Input tokens: {self.input_tokens}")
        print("-" * 30)
        print(f"Output tokens: {self.output_tokens}")
        print("-" * 30)
        print(
            f'Total Cost : ${(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000}')
        print("-" * 30)


def main():
    try:
        bot = ChatBot()
        bot.chat()
        bot.report()

    except ValueError as error:
        print(f"Configuration error: {error}")


if __name__ == "__main__":
    main()
