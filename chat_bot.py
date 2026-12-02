import dotenv  # pip install python-dotenv
import os

dotenv.load_dotenv()  # Helper function to access env variables.

llm = OpenAI(  # mainly used as clients in place of llm.
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1',
)


def bot(message):
    answer = "bot: Hello. how can i help you?"
    return answer


def main():
    user_input = input('Ask something')
    bot_answer = bot(user_input)
    print(bot_answer)


if __name__ == '__main__':
    main()
