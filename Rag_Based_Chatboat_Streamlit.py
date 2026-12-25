import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate


# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

load_dotenv()


# 2. CUSTOM CSS


st.markdown("""

<style>

/* Main background */
.stApp {
    background-color: #0E1117;
    color: white;
}

/* Header */
.main-title {
    font-size: 40px;
    font-weight: bold;
    color: #7C9CFF;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #AAB2C0;
    font-size: 17px;
    margin-bottom: 30px;
}

/* Buttons */
.stButton button {
    background-color: #5865F2;
    color: white !important;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #4752C4;
    color: white !important;
}

/* Chat input background and text */
.stChatInput textarea {
    background-color: #262B36 !important;
    color: white !important;
    -webkit-text-fill-color: white !important;
    caret-color: white !important;
}

/* Chat input placeholder */
.stChatInput textarea::placeholder {
    color: #B0B8C5 !important;
    -webkit-text-fill-color: #B0B8C5 !important;
    opacity: 1;
}

/* Spinner / Thinking text */
.stSpinner > div {
    color: #7C9CFF !important;
}

.stSpinner p {
    color: #FFFFFF !important;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    background-color: #1B202B;
    color: white !important;
    border-radius: 12px;
    padding: 10px;
}

/* General text */
.stMarkdown p,
.stMarkdown li {
    color: #E5E7EB;
}

/* Expander */
.streamlit-expanderHeader {
    color: white !important;
}

</style>

""", unsafe_allow_html=True)

load_dotenv()

# initialize embedding model
embeddings = OpenAIEmbeddings(
       model ="openai/text-embedding-3-small",
       base_url="https://openrouter.ai/api/v1",
       api_key=os.getenv("OPENROUTER_API_KEY"),
       
)

# initialize LLM
llm = ChatOpenAI(
       model ="nvidia/nemotron-3.5-lightning:free",
       temperature =1.5,
       base_url="https://openrouter.ai/api/v1",
       api_key=os.getenv("OPENROUTER_API_KEY"),
)

# 4. SESSION STATE

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# 5. HEADER

st.markdown(
    '<div class="main-title">📚 AI PDF Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload your PDF and ask questions using AI-powered RAG'
    '</div>',
    unsafe_allow_html=True
)

# 6. SIDEBAR

with st.sidebar:

    st.title("⚙️ Settings")

    st.markdown("### Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf","txt","csv"]
    )

    process_button = st.button(
        "🚀 Process PDF",
        use_container_width=True
    )

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### About")

    st.info(
        """
        This chatbot uses:

        - LangChain
        - OpenAI Embeddings
        - GPT-4.1-mini
        - ChromaDB
        - Streamlit

        Upload a PDF and start asking questions!
        """
    )


# 7. PROCESS PDF

if process_button:

    if uploaded_file is None:

        st.warning("Please upload a PDF first.")

    else:

        with st.spinner("Processing your PDF..."):

            try:

                # Save uploaded PDF temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                # Load PDF
                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                # Split into chunks
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(documents)

                if not chunks:
                    raise ValueError("No readable text found in PDF.")

                # Create vector database
                vector_store = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory="chroma_db"
                )

                # Store in session state
                st.session_state.vector_store = vector_store
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.messages = []

                st.success("PDF processed successfully!")

                st.write(f"📄 Document: {uploaded_file.name}")
                st.write(f"📑 Total Pages: {len(documents)}")
                st.write(f"🧩 Total Chunks: {len(chunks)}")

            except Exception as e:

                st.error(f"Error processing PDF: {e}")

            finally:

                    os.remove(temp_path)



# 8. DISPLAY DOCUMENT STATUS

if st.session_state.vector_store:

    st.success(
        f"✅ Active Document: {st.session_state.pdf_name}"
    )

else:

    st.info("👈 Upload and process a PDF to start chatting.")



# 9. CHAT INTERFACE


# for message in st.session_state.messages:

#     with st.chat_message(message["role"]):

#         st.markdown(message["content"])

#         if message["role"] == "assistant" and message.get("sources"):

#             with st.expander("📖 View Sources"):

#                 for source in message["sources"]:

#                     st.write(
#                         f"Page {source['page']}"
#                     )



# 10. ASK QUESTIONS

question = st.chat_input(
    "Ask something about your PDF..."
)

if question:

    if st.session_state.vector_store is None:

        st.warning("Please upload and process a PDF first.")

    else:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    # Retrieve relevant documents
                    retriever = st.session_state.vector_store.as_retriever(
                        search_kwargs={"k": 4}
                    )

                    relevant_docs = retriever.invoke(question)

                    # Prepare context
                    context = "\n\n".join(
                        doc.page_content
                        for doc in relevant_docs
                    )

                    # Prompt
                    prompt = ChatPromptTemplate.from_template("""
                    Answer the question using only the given context.

                    If the answer is not available in the context,
                    say "I don't know based on the provided document."

                    Context:
                    {context}

                    Question:
                    {question}

                    Answer:
                    """)

                    final_prompt = prompt.invoke({
                        "context": context,
                        "question": question
                    })

                    # Get response
                    response = llm.invoke(final_prompt)

                    answer = response.content

                    st.markdown(answer)

                    # Display sources
                    sources = []

                    with st.expander("📖 View Sources"):

                        for doc in relevant_docs:

                            page = doc.metadata.get(
                                "page", "Unknown"
                            )

                            page_number = (
                                page + 1 if isinstance(page, int)
                                else page
                            )

                            sources.append({
                                "page": page_number
                            })

                            st.write(f"📄 Page {page_number}")

                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Something went wrong: {e}")
