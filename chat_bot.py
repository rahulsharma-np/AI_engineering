import time

import dotenv  # pip install python-dotenv
import os
from openai import OpenAI  # pip install openai
import tiktoken  # pip install tiktoken
from transformers import AutoTokenizer  # pip install transformers


dotenv.load_dotenv()  # Helper function to access env variables.


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(  # the client: it holds your key and sends requests
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1',
        )
        self.messages = [
            {
                'role': 'system',
                'content': '''You are a helpful assistant.
                            If you do not know something, say "I don't know" instead of guessing.
                            Do not make up facts, links, or numbers.'''
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    def trim_messages(self, max_number=4):
        if len(self.messages) > max_number:
            return
        system_messages = [
            msg for msg in self.messages if msg['role'] == 'system']
        other_messages = [
            msg for msg in self.messages if msg['role'] != 'system']
        # Keep the last max_number messages
        trimmed_messages = other_messages[-max_number:]
        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5 == 0:
            return  # Skip summarization every 5 iterations
        system_messages = [
            msg for msg in self.messages if msg['role'] == 'system']
        other_messages = [
            msg for msg in self.messages if msg['role'] != 'system']

        early_messages, last_messages = (
            other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {
                    'role': 'system',
                            'content': 'You are a helpful assistant. Summarize the following conversation in a concise manner.'
                }, *early_messages
            ],
        )

        summarized_messages = {
            'role': 'system',
            'content': f'''summary of five early messages: {response.choices[0].message.content}'''
        }

        self.messages = [*system_messages, summarized_messages, *last_messages]
        print("summarization was successful. The first five messages have been summarized.")

    def bot(self, message):
        self.messages.append({
            'role': 'user',
            'content': message
        })
        response_text = ''
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True  # Stream the response for faster output
        )

        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)  # Simulate typing effect

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()  # Print a newline after the streamed response

    # response_text = response.choices[0].message.content
        self.messages.append(
            {
                'role': 'assistant',
                'content': response_text
            }
        )

        self.trim_messages()
        self.summarize_messages()

    # self.total_tokens += response.usage.total_tokens
    # self.input_tokens += response.usage.prompt_tokens
    # self.output_tokens += response.usage.completion_tokens

        return response_text

    def chat(self):
        encoding = AutoTokenizer.from_pretrained('openai/gpt-oss-20b')
        while True:
            self.iteration += 1
            user_input = input(
                'Ask something: (type "q" to quit): ').strip().lower()
            if user_input == 'q':
                print("Good luck !")
                break

            token_count = len(encoding.encode(user_input))
            print(f'Token count: {token_count}')
            if token_count > 10:
                print("Your input exceeds the limit. Try a shorter prompt.")
                continue

            if self.total_tokens > 2000:
                print('Unfortunately, you exceeded the total token limit for today')
                break

            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)
        print(
            f'Estimated cost: ${(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1000_000}')


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()
    # tracking tokens at conversation time.
    print(f'Consumed tokens: {bot.total_tokens}')


if __name__ == '__main__':
    main()
