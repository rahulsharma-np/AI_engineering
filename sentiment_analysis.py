import dotenv
import os
from openai import OpenAI
from transformers import pipeline


dotenv.load_dotenv()  # Helper function to access env variables.


class Analyzer:
    def __init__(self):
        # the client: it holds your key and sends requests
        self.classifier = pipeline("zero-shot-classification",
                                   model="typeform/distilbert-base-uncased-mnli")

        # self.llm = OpenAI(  # the client: it holds your key and sends requests
        #     api_key=os.getenv('GROQ_API_KEY'),
        #     base_url='https://api.groq.com/openai/v1',
        # )

    # if we move on LLM is replaced by classifier = pipeline("")

        self.messages = [
            {
                'role': 'system',
                'content': '''Classify the sentiment of the following text as positive, negative, or neutral.'''
            },

            {
                'role': 'user',
                'content': '''Cafe is absolutely amazing!'''
            },
            {
                'role': 'assistant',
                'content': '''Sentiment: positive'''
            },
            {
                'role': 'user',
                'content': '''The wait is too long!'''
            },
            {
                'role': 'assistant',
                'content': '''Sentiment: negative'''
            },
            {
                'role': 'user',
                'content': '''It was okay, nothing special.'''
            },
            {
                'role': 'assistant',
                'content': '''Sentiment: neutral'''
            }
        ]

    def sentiment_analysis(self, text):

        # define label i.e for the output positive, negative or neutral
        label = ['Finances', 'musics', 'sports']
        result = self.classifier(text, candidate_labels=label)
        # response = self.llm.chat.completions.create(
        #     model='openai/gpt-oss-20b',
        #     temperature=0.1,
        #     messages=[
        #         *self.messages,
        #         {
        #             'role': 'user',
        #             'content': text
        #         }
        #     ],
        # )
        return result['labels'][0]  # response.choices[0].message.content


def main():
    analyzer = Analyzer()
    result = analyzer.sentiment_analysis(
        "a boy is playing a guitar in a park with his friends and family")
    print(result)


if __name__ == "__main__":
    main()
