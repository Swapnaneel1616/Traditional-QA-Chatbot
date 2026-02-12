from PyPDF2 import PdfReader

def extract_text_from_pdf(pdf_file):
    """Extracts all raw text from an uploaded PDF file."""
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted
    return text