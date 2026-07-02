
from rag.chunking import chunk_data
from rag.pdf_loader import extract_text_from_pdf
from rag.retrieval import retrieve_top_k
from rag.reader import extract_answer_after_retrieval
from rag.embedding import embed_chunks



def process_document(pdf_path,
                     embedding_tokenizer,
                     embedding_model):
    print(f"Processing document: {pdf_path}")
    # text = extract_text_from_pdf(pdf_path)
   

    chunks = chunk_data(pdf_path, 180, 40)
    print(f"Extracting text page wise from pdf document: {len(chunks)} chunks found.")
    chunks_embedded = embed_chunks(
        chunks,
        embedding_tokenizer,
        embedding_model
    )

    return chunks_embedded

def answer_question(question,
                    embedded_chunks,
                    embedding_tokenizer,
                    embedding_model,
                    qa_tokenizer,
                    qa_model,
                    k):

    retrieved_chunks = retrieve_top_k(
        question,
        embedded_chunks,
        embedding_tokenizer,
        embedding_model,
        k
    )

    answers = extract_answer_after_retrieval(
        question,
        retrieved_chunks,
        qa_tokenizer,
        qa_model
    )

    return answers