import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI-Powered Document Assistant")
st.write(
    "Upload your documents, ask questions, "
    "generate summaries and get AI-powered answers."
)

# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙️ Settings")

api_key = st.sidebar.text_input(
    "Enter Gemini API Key",
    type="password"
)

st.sidebar.info(
    "Your AI assistant uses Gemini API, "
    "prompt engineering and RAG."
)

# ---------------- DOCUMENT UPLOAD ----------------

uploaded_file = st.file_uploader(
    "📄 Upload your PDF or TXT document",
    type=["pdf", "txt"]
)

# ---------------- READ DOCUMENT ----------------

def read_document(file):
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    return file.getvalue().decode(
        "utf-8",
        errors="ignore"
    )

# ---------------- TEXT CHUNKING ----------------

def chunk_text(text, size=150):
    words = text.split()

    return [
        " ".join(words[i:i + size])
        for i in range(0, len(words), size)
    ]

# ---------------- RAG RETRIEVAL ----------------

def retrieve_context(question, chunks, vectorizer, vectors):
    query_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        query_vector,
        vectors
    )[0]

    top_indices = scores.argsort()[-3:][::-1]

    context = "\n\n".join(
        chunks[i] for i in top_indices
    )

    return context, top_indices

# ---------------- GEMINI AI ----------------

def generate_answer(client, context, question):

    prompt = f"""
    You are an intelligent AI Document Assistant.

    Answer the user's question using only
    the provided document context.

    Instructions:
    1. Understand the question carefully.
    2. Give clear and accurate answers.
    3. Use simple language.
    4. Do not invent information.
    5. If the answer is unavailable,
       clearly mention that.
    6. Use bullet points when useful.

    Document Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

# ---------------- AI TOOLS ----------------

def summarize_document(client, text):

    prompt = f"""
    Summarize the following document.

    Provide:
    1. Main topic
    2. Important points
    3. Key information
    4. Conclusion

    Document:
    {text[:20000]}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

# ---------------- MAIN APPLICATION ----------------

if uploaded_file:

    try:
        document_text = read_document(uploaded_file)

        if not document_text.strip():
            st.error("No readable text found in this document.")

        else:
            st.success("✅ Document uploaded successfully!")

            chunks = chunk_text(document_text)

            if not chunks:
                st.warning("No text chunks found.")

            else:
                vectorizer = TfidfVectorizer()
                vectors = vectorizer.fit_transform(chunks)

                st.info(
                    f"Document processed into {len(chunks)} sections."
                )

                tab1, tab2 = st.tabs([
                    "💬 Ask Questions",
                    "📝 Summarize Document"
                ])

                with tab1:

                    question = st.text_input(
                        "Ask a question about your document:"
                    )

                    if st.button("Get AI Answer"):

                        if not question.strip():
                            st.warning("Please enter a question.")

                        elif not api_key:
                            st.warning(
                                "Please enter your Gemini API key."
                            )

                        else:
                            try:
                                client = genai.Client(
                                    api_key=api_key
                                )

                                context, top_indices = retrieve_context(
                                    question,
                                    chunks,
                                    vectorizer,
                                    vectors
                                )

                                with st.spinner(
                                    "AI is analyzing your document..."
                                ):
                                    answer = generate_answer(
                                        client,
                                        context,
                                        question
                                    )

                                st.subheader("💡 AI Answer")
                                st.write(answer)

                                st.subheader(
                                    "📄 Retrieved Document Sections"
                                )

                                for i, index in enumerate(
                                    top_indices,
                                    start=1
                                ):
                                    with st.expander(
                                        f"Source Section {i}"
                                    ):
                                        st.write(chunks[index])

                            except Exception:
                                st.error(
                                    "Unable to generate an answer. "
                                    "Check your API key and try again."
                                )

                with tab2:

                    if st.button("Generate Summary"):

                        if not api_key:
                            st.warning(
                                "Please enter your Gemini API key."
                            )

                        else:
                            try:
                                client = genai.Client(
                                    api_key=api_key
                                )

                                with st.spinner(
                                    "Generating document summary..."
                                ):
                                    summary = summarize_document(
                                        client,
                                        document_text
                                    )

                                st.subheader("📝 Document Summary")
                                st.write(summary)

                            except Exception:
                                st.error(
                                    "Unable to generate summary. "
                                    "Please check your API key."
                                )

    except Exception:
        st.error(
            "Unable to process this document. "
            "Please check the file and try again."
        )

else:
    st.info(
        "👆 Upload a PDF or TXT document to get started."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Built with Python, Streamlit, Google Gemini API "
    "and Retrieval-Augmented Generation (RAG)."
)
