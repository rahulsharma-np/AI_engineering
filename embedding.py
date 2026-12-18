import dotenv
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer

dotenv.load_dotenv()  # Helper function to access env variables.

model = SentenceTransformer(
    'sentence-transformers/all-MiniLM-L6-v2')  # Load the model
sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day"
]


def main():
    pass


if __name__ == "__main__":
    main()
