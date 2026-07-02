import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

def load_reader_model():
    qa_model_name = "distilbert-base-cased-distilled-squad"
    qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
    qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_model_name)
    return qa_tokenizer, qa_model

def best_select_span(start_logits, end_logits, max_answer_length):
    start_logits = start_logits[0]
    end_logits = end_logits[0]

    best_score = -float("inf")
    max_score = -float("inf")
    best_start = 0
    best_end = 0

    seq_len = start_logits.shape[0]

    for s in range(len(start_logits)):
        for e in range(s, min(s + max_answer_length, len(end_logits))):
            score = start_logits[s] + end_logits[e]
    
            if score > max_score:
                max_score = score
                best_start = s
                best_end = e

    return best_start, best_end, max_score

def extract_qna(question, context, tokenizer, model, max_length, max_answer_length):
    encoded_input = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=max_length)
    with torch.no_grad():
        model_outputs = model(**encoded_input)

    start_logits = model_outputs.start_logits
    end_logits = model_outputs.end_logits
    
    # print("start_logits shape:")
    # print(start_logits.shape)
    
    # print("\nend_logits shape:")
    # print(end_logits.shape)

    start_index, end_index, span_score = best_select_span(start_logits, end_logits, max_answer_length)
    # print("Start:")
    # print(start_index)
    
    # print("End:")
    # print(end_index)

    answer_token_ids = encoded_input["input_ids"][0][start_index : end_index + 1]

    predicted_answer = tokenizer.decode(
        answer_token_ids,
        skip_special_tokens=True
    ).strip()

    start_probability = torch.softmax(start_logits, dim=-1)[0, start_index].item()
    end_probability = torch.softmax(end_logits, dim=-1)[0, end_index].item()

    confidence_score = (start_probability + end_probability) / 2
    
    # print("Question:")
    # print(question)
    
    # print("\nPredicted Answer:")
    # print(predicted_answer)

    # print("\nSpan Score:")
    # print(span_score)

    # print("\nConfidence Score:")
    # print(confidence_score)
    return span_score, predicted_answer, context


# now running the question on all the chunks and give score, 
# based on which best answer is selected
def get_chunk_with_best_answer(question, chunks, tokenizer, model, max_length, max_answer_length, top_k):
    best_answers = []    
    i=1
    print("Going through Chunks: ")
    for chunk in chunks: 
        print("Chunk ", i)
        context = chunk['text']
        page = chunk['page_number']
        span_score, predicted_answer, context = extract_qna(question, context, tokenizer, model, max_length = 500, 
                    max_answer_length=40)
        best_answers.append({
            "Page": page,
            "Score": span_score.numpy(),
            "Answer": predicted_answer,
            "Source" : context,
        })
        i= i+1
    print("Visited Chunks Completely!!!")
    top_answers = sorted(best_answers, key=lambda x: x["Score"], reverse=True)
    return top_answers


def extract_answer_after_retrieval(question, chunks, tokenizer, model):
    # We need two separate models, one for embedding and one for extract answer from 
    # context (reader model) so here using qa_tokenizer and qa_model for extraction purpose
    answers = []
    for idx,chunk in enumerate(chunks):
        if (idx + 1) % 5 == 0 :
            print(f"Processed {idx + 1}/{len(chunks)} chunks...")
        context = chunk['Context']
        page = chunk['Page']
        chunk_id = chunk['Chunk']
        sim_score = chunk['SS']
        span_score, predicted_answer, context = extract_qna(question, context, tokenizer, model, max_length = 500, 
                    max_answer_length=40)
        
        # Filter first, then rank
        if predicted_answer.strip() == "":
            continue
        # if span_score < span_score_threshold:
        #     continue
            
        answers.append({
            "Page": page,
            "Chunk": chunk_id,
            "Span_Score": span_score,
            "Sim_Score": sim_score,
            "Answer": predicted_answer,
            "Source" : context,
        })

    # calculating final score from Similarity score and Span score, as reader score comes from 
    # span score and retriver score comes from similarity score. So normailizing span score and
    # than applying formula
    span_scores = [ans["Span_Score"] for ans in answers]

    min_span = min(span_scores)
    max_span = max(span_scores)
    
    for ans in answers:
        # since span score is on completely different scales, so normalizing it
        normalized_span = (ans["Span_Score"] - min_span) / (max_span - min_span + 1e-12)
        ans["Final_Score"] = (0.3 * ans["Sim_Score"] + 0.7 * normalized_span)
        
    final_answers = sorted(answers, key=lambda x: x["Final_Score"], reverse=True)
    return final_answers
