import dotenv  # pip install python-dotenv
import os
from openai import OpenAI  # pip install openai

dotenv.load_dotenv()  # Helper function to access env variables.

llm = OpenAI(  # the client: it holds your key and sends requests
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1',
)


def bot(message):
    response = llm.chat.completions.create(
        model='openai/gpt-oss-20b',
        messages=[{
            'role': 'user',
            'content': message
        }],
        temperature=1,
        max_completion_tokens=2048,
        top_p=1,
        reasoning_effort='medium',
        # generate a peice and display it all at once, rather than streaming it in chunks(groups of token alltogether at one time)
        stream=False,
        stop=None


    )
    return response.choices[0].message.content


def chat():
    while True:
        user_input = input(
            'Ask something: (type "q" to quit): ').strip().lower()
        if user_input == 'q':
            print("Good luck !")
            break
        bot_answer = bot(user_input)
        print(bot_answer)


def main():
    chat()


if __name__ == '__main__':
    main()
