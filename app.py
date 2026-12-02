import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI-Powered Document Assistant")

st.write(
    "Upload your PDF or TXT document, ask questions "
    "and generate summaries using Artificial Intelligence."
)


# =====================================
# 2. SIDEBAR SETTINGS
# =====================================

st.sidebar.title("⚙️ Settings")

api_key = st.sidebar.text_input(
    "Enter Gemini API Key",
    type="password"
)

st.sidebar.info(
    "Powered by Google Gemini API, "
    "Prompt Engineering and RAG."
)


# =====================================
# 3. DOCUMENT UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "📄 Upload your PDF or TXT document",
    type=["pdf", "txt"]
)


# =====================================
# 4. READ DOCUMENT
# =====================================

def read_document(file):

    if file.name.lower().endswith(".pdf"):

        reader = PdfReader(file)

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

        return text

    return file.getvalue().decode(
        "utf-8",
        errors="ignore"
    )


# =====================================
# 5. TEXT CHUNKING
# =====================================

def chunk_text(text, size=150):

    words = text.split()

    chunks = [
        " ".join(words[i:i + size])
        for i in range(0, len(words), size)
    ]

    return [
        chunk for chunk in chunks if chunk.strip()
    ]


# =====================================
# 6. RAG DOCUMENT RETRIEVAL
# =====================================

def retrieve_context(
    question,
    chunks,
    vectorizer,
    vectors
):

    query_vector = vectorizer.transform(
        [question]
    )

    scores = cosine_similarity(
        query_vector,
        vectors
    )[0]

    top_indices = scores.argsort()[-3:][::-1]

    context = "\n\n".join(
        chunks[i] for i in top_indices
    )

    return context, top_indices


# =====================================
# 7. GEMINI AI ANSWER GENERATION
# =====================================

def generate_answer(
    client,
    context,
    question
):

    prompt = f"""
You are an intelligent AI Document Assistant.

Answer the user's question using only the
information provided in the document context.

Instructions:

1. Understand the question carefully.
2. Give clear and accurate answers.
3. Use simple language.
4. Use bullet points when helpful.
5. Do not invent information.
6. If the answer is unavailable in the
   document, clearly mention that.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not response.text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    return response.text


# =====================================
# 8. DOCUMENT SUMMARIZATION TOOL
# =====================================

def summarize_document(client, text):

    prompt = f"""
You are an AI Document Summarization Assistant.

Summarize the following document.

Include:

1. Main topic
2. Important points
3. Key information
4. Conclusion

Use simple and understandable language.

DOCUMENT:

{text[:20000]}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not response.text:
        raise ValueError(
            "Gemini returned an empty summary."
        )

    return response.text


# =====================================
# 9. MAIN APPLICATION
# =====================================

if uploaded_file:

    try:

        document_text = read_document(
            uploaded_file
        )

        if not document_text.strip():

            st.error(
                "No readable text found in this document."
            )

        else:

            st.success(
                "✅ Document uploaded successfully!"
            )

            chunks = chunk_text(document_text)

            if not chunks:

                st.warning(
                    "No document sections found."
                )

            else:

                st.info(
                    f"Document processed into "
                    f"{len(chunks)} sections."
                )

                # Prepare document search

                vectorizer = TfidfVectorizer()

                vectors = vectorizer.fit_transform(
                    chunks
                )

                # Create two application tabs

                tab1, tab2 = st.tabs([
                    "💬 Ask Questions",
                    "📝 Summarize Document"
                ])

                # =================================
                # 10. QUESTION ANSWERING
                # =================================

                with tab1:

                    st.subheader(
                        "💬 Ask Your Document"
                    )

                    question = st.text_input(
                        "Ask a question about your document:"
                    )

                    if st.button("Get AI Answer"):

                        if not question.strip():

                            st.warning(
                                "Please enter a question."
                            )

                        elif not api_key.strip():

                            st.warning(
                                "Please enter your Gemini API key."
                            )

                        else:

                            try:

                                client = genai.Client(
                                    api_key=api_key.strip()
                                )

                                context, top_indices = (
                                    retrieve_context(
                                        question,
                                        chunks,
                                        vectorizer,
                                        vectors
                                    )
                                )

                                with st.spinner(
                                    "AI is analyzing your document..."
                                ):

                                    answer = generate_answer(
                                        client,
                                        context,
                                        question
                                    )

                                st.subheader(
                                    "💡 AI Answer"
                                )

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

                                        st.write(
                                            chunks[index]
                                        )

                            except Exception as e:

                                st.error(
                                    f"Gemini API error: {e}"
                                )

                # =================================
                # 11. DOCUMENT SUMMARIZATION
                # =================================

                with tab2:

                    st.subheader(
                        "📝 Document Summary"
                    )

                    if st.button(
                        "Generate Summary"
                    ):

                        if not api_key.strip():

                            st.warning(
                                "Please enter your Gemini API key."
                            )

                        else:

                            try:

                                client = genai.Client(
                                    api_key=api_key.strip()
                                )

                                with st.spinner(
                                    "Generating document summary..."
                                ):

                                    summary = summarize_document(
                                        client,
                                        document_text
                                    )

                                st.subheader(
                                    "📚 Summary Results"
                                )

                                st.write(summary)

                            except Exception as e:

                                st.error(
                                    f"Gemini API error: {e}"
                                )

    except Exception as e:

        st.error(
            f"Document processing error: {e}"
        )


# =====================================
# 12. FOOTER
# =====================================

st.divider()

st.caption(
    "AI-Powered Document Assistant | "
    "Python | Streamlit | Google Gemini | RAG"
)
