import re

def clean_text(text):
    text = re.sub(r"\s", " ", text)
    return text.strip()


#Checking token length of each chunk
def check_token_length(question, chunks, tokenizer):
    token_length_per_chunk = []
    for chunk in chunks:
        context = chunk['text']
        encoded_inputs = tokenizer(question, context, truncation=False, return_tensors="pt")
        token_length_per_chunk.append({
            "chunk_id": chunk['chunk_id'],
            "page_number": chunk['page_number'],
            "num_words": chunk['num_words'],
            "token_length": encoded_inputs['input_ids'].shape[1]
        })

    return token_length_per_chunk