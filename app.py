import pandas as pd
import streamlit as st
from pathlib import Path
from rag.pipeline import answer_question, process_document
from rag.reader import load_reader_model
from rag.embedding import load_embedding_model

st.title("📄 Research Lens")
st.caption("AI-powered Research Paper Question Answering")
st.subheader("Ask questions from your research papers.")


uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file is not None:
    st.success("✅ Upload successful!")
    st.write("File name:", uploaded_file.name)
    st.write("File size:", uploaded_file.size / 1024, "KB")
    save_path = Path("uploaded_pdfs") / uploaded_file.name
    save_path.parent.mkdir(exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    tokenizer, model = load_embedding_model()
    chunks_embedded = process_document(save_path, tokenizer, model)
else:
    st.info("Please upload a Text based PDF file.")

if uploaded_file and len(chunks_embedded) > 0:
    question = st.text_input(
        "Ask a question about the uploaded PDF"
    )
    ask_button = st.button("Ask Question")
    if ask_button:
        with st.spinner("Searching..."):
            qa_tokenizer, qa_model = load_reader_model()
            answers = answer_question(
                question,
                chunks_embedded,
                tokenizer,
                model,
                qa_tokenizer,
                qa_model,
                20
            )

            print("chunks answers", answers)

            df = pd.DataFrame(answers)
            # Convert any tensor values to native Python types
            df["Span_Score"] = df["Span_Score"].apply(
                lambda x: x.item() if hasattr(x, "item") else x
            )
            df["Final_Score"] = df["Final_Score"].apply(
                lambda x: x.item() if hasattr(x, "item") else x
            )

            st.subheader("Best Answer")
            st.write(df.iloc[0]["Answer"])
            st.subheader("All Retrieved Answers")
            # st.dataframe(df)
            display_df = df.copy()

            display_df["Source"] = display_df["Source"].str[:150] + "..."
            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )