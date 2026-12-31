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
    print(response.usage_metadata)  # gives input_output_total_tokens
    # fetch empty list cause llm is not using any tools
    print(response.tool_calls)


if __name__ == "__main__":
    main()
