import dotenv
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()  # Helper function to access env variables.

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = 'I am feeling great today'

    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    results = util.semantic_search(query_embedding, embeddings, top_k=2)

    print(results)

    # Nicer output: results[0] holds the hits for the first (only) query
    for hit in results[0]:
        print(f"{hit['score']:.3f}  {sentences[hit['corpus_id']]}")


if __name__ == "__main__":
    main()
