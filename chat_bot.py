import dotenv  # pip install python-dotenv
import os
from openai import OpenAI  # pip install openai

dotenv.load_dotenv()  # Helper function to access env variables.

llm = OpenAI(  # the client: it holds your key and sends requests
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1',
)

messages = [
    {
        'role': 'system',
        'content': '''You are a helpful assistant.
                    If you do not know something, say "I don't know" instead of guessing.
                    Do not make up facts, links, or numbers.'''
    }
]

total_tokens = 0


def bot(message):
    global total_tokens
    messages.append({
        'role': 'user',
        'content': message
    })
    # tokens

    response = llm.chat.completions.create(
        model='openai/gpt-oss-20b',
        messages=messages,
        # temperature=1,
        # max_completion_tokens=2048,
        # top_p=1,
        # reasoning_effort='medium',
        # # generate a peice and display it all at once, rather than streaming it in chunks(groups of token alltogether at one time)
        # stream=False,
        # stop=None


    )
    response_text = response.choices[0].message.content
    messages.append(
        {
            'role': 'assistant',
            # llm answers the user message and we append it to the messages list
            'content': response_text
        }
    )

    total_tokens = total_tokens + response.usage.total_tokens

    return response_text


def chat():
    while True:
        user_input = input(
            'Ask something: (type "q" to quit): ').strip().lower()
        if user_input == 'q':
            print("Good luck !")
            break
        bot_answer = bot(user_input)
        print(bot_answer)
        print(f'Consumed tokens: {total_tokens}')


def main():
    chat()
    print(f'Consumed tokens: {total_tokens}')


if __name__ == '__main__':
    main()
