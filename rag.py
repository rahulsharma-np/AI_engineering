from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib  # id generation model b

logging.getLogger("pypdf").setLevel(logging.ERROR)


model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={'normalize_embeddings': True}
)
vectorstore = Chroma(
    collection_name="medical_store",
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)


def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def read_pdf_file(file_name):
    docs = []
    reader = PdfReader(file_name)

    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or "",
                       metadata={"source": file_name, "page": i+1})
        docs.append(doc)

    return docs


def main():
    docs = read_pdf_file("symptoms.pdf")
    # print(f"Read {len(docs)} documents from the PDF file.")
    # print(docs[24])
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(docs)
    ids = generate_id(chunks)
    # print(ids[0])  # fetching first chunk idof doc object.
    vectorstore.add_documents(chunks, ids=ids)
    while True:
        user_input = input(
            'Ask something: (type "q" to quit): ').strip().lower()
        if user_input == 'q':
            print("Good luck !")
            break
        retrieved_chunks = vectorstore.similarity_search_with_score(
            user_input, k=3)
    # all_docs = vectorstore.get()
    # print(len(all_docs["documents"]))
    # print(all_docs["documents"][0])
    # print(f'len(chunks)): {len(chunks)}')
    # print(f'first chunks: {chunks[0]}')
    # texts = [chunk.page_content for chunk in chunks]
    # vectors = model.embed_documents(texts)
    # print(f"Number of vectors: {len(vectors)}")
    # print(f"first vector dimension : {len(vectors[0])}")


if __name__ == "__main__":
    main()
