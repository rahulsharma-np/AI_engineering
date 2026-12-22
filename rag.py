from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging

logging.getLogger("pypdf").setLevel(logging.ERROR)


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
    print(f'len(chunks)): {len(chunks)}')
    print(f'first chunks: {chunks[0]}')


if __name__ == "__main__":
    main()
