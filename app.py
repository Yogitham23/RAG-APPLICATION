
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# 1. Load environment variables

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


# 2. Streamlit UI

st.set_page_config(
    page_title="RAG Application - PDF Question Answering",
    page_icon="📚"
)

st.title("📚 RAG Application - PDF Question Answering")

st.write("Upload a PDF and ask questions from the document.")


# 3. Upload PDF

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# 4. Process PDF

if uploaded_file is not None:

    pdf_path = "temp.pdf"

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")


    # 5. Load PDF

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    st.write(f"📄 Pages loaded: {len(documents)}")


    # 6. Split documents into chunks

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=5
    )

    chunks = text_splitter.split_documents(documents)

    st.write(f"Number of chunks: {len(chunks)}")


    # 7. Create embeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    # 8. Create vector database

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    st.success("Vector database created!")


    # 9. Ask a question

    question = st.text_input(
        "Ask a question about your PDF:"
    )


    if question:

        # 10. Similarity search

        retrieved_docs = vectorstore.similarity_search(
            question,
            k=5
        )


        # 11. Create context

        context = "\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )


        # 12. Create LLM

        if not groq_api_key:
            st.error("Groq API key not found. Please check your .env file.")
            st.stop()

        llm = ChatGroq(
            api_key=groq_api_key,
            model="openai/gpt-oss-20b",
            temperature=0.1
        )


        # 13. Create prompt

        prompt = ChatPromptTemplate.from_template(
            """
            You are a helpful AI assistant.

            Answer the question using ONLY the
            information provided in the context.

            If the answer is not available in the context,
            say "I don't know based on the document."

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        )


        # 14. Generate answer

        final_prompt = prompt.format(
            context=context,
            question=question
        )

        response = llm.invoke(final_prompt)


        # 15. Display answer

        st.subheader("Answer")

        st.write(response.content)


        # 16. Display retrieved chunks

        with st.expander("View Retrieved Context"):

            for i, doc in enumerate(retrieved_docs):

                st.write(f"### Retrieved Chunk {i + 1}")

                st.write(doc.page_content)

                page = doc.metadata.get("page")

                if isinstance(page, int):
                    st.write(f"Page: {page + 1}")
                else:
                    st.write("Page: Unknown")
