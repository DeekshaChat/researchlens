from rag.pdf_loader import extract_text_from_pdf
from rag.utils import clean_text 


def chunk_data(pdf_path, chunk_size, overlap, min_chunk_words=40):
    pdf_data = extract_text_from_pdf(pdf_path)
    # df = pd.DataFrame(pdf_data)
   
    chunks = []
    chunk_id = 0
    for dt in pdf_data:
        words = dt['text'].split()
        start = 0
        while start < len(words):
            end = min((start + chunk_size), len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)
            chunk_text = clean_text(chunk_text)
            if len(chunk_words) >= min_chunk_words:
                chunks.append({
                    "chunk_id": chunk_id,
                    "start_index": start,
                    "end_index": end,
                    "page_number": dt['page'],
                    "text": chunk_text,
                    "num_words": len(chunk_words),
                    "num_characters": len(chunk_text),
                })
                chunk_id = chunk_id +  1

            if end == len(words):
                break
            start = end - overlap
            
                
    # df2 = pd.DataFrame(chunks) 
    # print(df2)
    return chunks