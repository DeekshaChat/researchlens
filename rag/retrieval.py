import numpy as np
from rag.embedding import embed

def retrieve_top_k(query, chunk_vectors, tokenizer, model, k):
    query_vector = embed(query, tokenizer, model)
    query_vector = query_vector.squeeze().cpu().numpy()

    similarity_score = []
    for idx, chunk in enumerate(chunk_vectors):
        if (idx + 1) % 5 == 0 :
            print(f"Retriving {idx + 1}/{len(chunk_vectors)} chunks...")
        chunk_vector = chunk['embedded']
        chunk_vector = chunk_vector.squeeze().cpu().numpy()
        
        query_vector_norm = np.linalg.norm(query_vector)
        chunk_vector_norm = np.linalg.norm(chunk_vector)
        if query_vector_norm == 0 or chunk_vector_norm == 0:
            similarity = 0
        else:
            query_vector /= query_vector_norm
            chunk_vector /= chunk_vector_norm
            similarity = np.dot(query_vector, chunk_vector)
        
        similarity_score.append({
            "Context": chunk['text'],
            "Page": chunk['page_number'],
            "Chunk": chunk['chunk_id'],
            "SS": similarity,
        })

    similarity_score = sorted(similarity_score, key=lambda x: x["SS"], reverse=True)
    print(f"Retrived Top {k} chunks")
    return similarity_score[:k]


