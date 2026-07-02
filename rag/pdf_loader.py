import fitz
from rag.utils import clean_text  # PyMuPDF

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pdf_data_page_wise = []
    
    for page_index, page in enumerate(doc):
        raw_text = page.get_text()
        cleaned = clean_text(raw_text)
        pdf_data_page_wise.append({
            "page": page_index+1,
            "text": cleaned,
            "characters": len(cleaned)
        })
    doc.close()
    return pdf_data_page_wise