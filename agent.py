import dotenv
from langchain_groq import ChatGroq

dotenv.load_dotenv()


llm = ChatGroq(
    model='openai/gpt-oss-20b',
    temperature=0.5
)


def main():
    pass


if __name__ == "__main__":
    main()
