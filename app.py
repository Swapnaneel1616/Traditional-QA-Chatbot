import os
import streamlit as st
from dotenv import load_dotenv
from pdf_handler import extract_text_from_pdf
from logic import process_text_to_vectorstore, get_rag_chain

def main():
    load_dotenv()
    # Priority: ensure API key is available for LangChain
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Please set your OPENAI_API_KEY in the .env file.")
        return

    st.set_page_config(page_title="ASK Your PDF")
    st.header("Ask your PDF (......)")

    pdf = st.file_uploader("UPLOAD YOUR PDF", type="pdf")

    if pdf is not None:
        # Use st.cache_resource to avoid re-embedding the PDF on every click
        if "vector_store" not in st.session_state:
            with st.spinner("Analyzing PDF..."):
                text = extract_text_from_pdf(pdf)
                st.session_state.vector_store = process_text_to_vectorstore(text)
        
        user_question = st.text_input("Ask any questions about your pdf")
        
        if user_question:
            chain = get_rag_chain(st.session_state.vector_store)
            response = chain.invoke({"input": user_question})
            st.write(response["answer"])

if __name__ == '__main__':
    main()