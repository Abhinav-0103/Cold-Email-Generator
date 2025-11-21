import streamlit as st
from langchain_community.document_loaders import WebBaseLoader

from chains import Chain
from utils import clean_text

def create_streamlit_app(llm, clean_text):
    st.set_page_config(layout="wide", page_title="Personalized Email Generator", page_icon="📧")
    
    st.markdown("""
    <style>
    .reportview-container {
        background: #f0f2f6;
    }
    .sidebar .sidebar-content {
        background: #ffffff;
    }
    h1 {
        color: #1f77b4;
    }
    .stButton>button {
        color: white;
        background-color: #1f77b4;
        border-radius: 5px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.title("📧 Personalized Email Generator")
    st.subheader("Generate personalized emails from job descriptions.")

    with st.sidebar:
        st.header("About")
        st.write("This is a tool which helps you generate personalized emails from job descriptions.")
        st.write("Powered by LangChain and Llama 3.1.")

    col1, col2 = st.columns([3, 1])
    
    with col1:
        url_input = st.text_input("Enter a Job URL:", value="", placeholder="Enter a job posting URL")
    
    with col2:
        st.write("")
        st.write("")
        submit_button = st.button("Generate Email")

    if submit_button:
        with st.spinner("Processing..."):
            try:
                loader = WebBaseLoader([url_input])
                data = clean_text(loader.load().pop().page_content)
                job = llm.extract_jobs(data)
                email = llm.write_mail(job)
                
                st.success("Email Generated Successfully!")
                st.markdown("### Generated Email:")
                st.code(email, language='markdown')
            except Exception as e:
                st.error(f"An Error Occurred: {e}")

if __name__ == "__main__":
    chain = Chain()
    create_streamlit_app(chain, clean_text)