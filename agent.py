import dotenv
from langchain_groq import ChatGroq

dotenv.load_dotenv()


llm = ChatGroq(
    model='openai/gpt-oss-20b',
    temperature=0.5
)


def main():
    response = llm.invoke("whats about you?")
    print(response.content)
    print(response.response_metadata)


if __name__ == "__main__":
    main()
