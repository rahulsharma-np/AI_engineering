import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

dotenv.load_dotenv()


def get_weather(city: str) -> dict:
    '''
    Get the current weather for a city.
    Arg:
        city: the name of the city
    '''
    return {'city': city, 'weather': 'sunny, 22C'}


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.5
        )
        self.messages = [SystemMessage('Give short answers!')]

    def chat_loop(self):
        while True:
            user_input = input('Ask something (type "q" to quit): ').strip()

            if user_input.lower() == 'q':
                print("Good luck!")
                break

            if not user_input:
                continue

            # these must be inside the while loop
            self.messages.append(HumanMessage(user_input))
            response = self.llm.invoke(self.messages)
            self.messages.append(response)
            print(response.content)


def main():
    agent = Agent()
    agent.chat_loop()
    # response = llm.invoke("whats about you?")
    # print(response.content)
    # print(response.usage_metadata)  # gives input_output_total_tokens
    # # fetch empty list cause llm is not using any tools
    # print(response.tool_calls)


if __name__ == "__main__":
    main()
