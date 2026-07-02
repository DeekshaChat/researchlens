import torch
from transformers import AutoTokenizer, AutoModel

def load_embedding_model():
    # embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"

    # since all-MiniLM-L6-v2 isn't designed specifically for retrieval so using BAAI model
    embed_model_name = "BAAI/bge-small-en-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
    model = AutoModel.from_pretrained(embed_model_name)
    return tokenizer, model

def embed(text, tokenizer, model):
    tokens = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        output = model(**tokens)

    token_embeddings = output.last_hidden_state
    attention_mask = tokens["attention_mask"]
    
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    
    embeddings = (token_embeddings * mask).sum(1) / mask.sum(1)
    # Mean pooling over token embeddings
    # return output.last_hidden_state.mean(dim=1).squeeze().numpy()

    return embeddings


def embed_chunks(chunks, tokenizer, model):
    embedded_chunks = []
    for idx, chunk in enumerate(chunks):
        if (idx + 1) % 20 == 0 :
            print(f"Processed {idx + 1}/{len(chunks)} chunks...")
        embeddedText = embed(chunk['text'], tokenizer, model)
        embedded_chunks.append({
            **chunk,
            'embedded': embeddedText
        })
    return embedded_chunks
    
