import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

st.set_page_config(page_title="Chat With Your Documents", page_icon="📚")

st.title("📚 Chat With Your Documents")
st.write("Upload a PDF or TXT file and ask questions about it.")

api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")

uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "txt"]
)

def read_document(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
    return file.getvalue().decode("utf-8", errors="ignore")

def chunk_text(text, size=150):
    words = text.split()
    return [
        " ".join(words[i:i + size])
        for i in range(0, len(words), size)
    ]

if uploaded_file:
    text = read_document(uploaded_file)

    if not text.strip():
        st.error("No readable text found in this document.")
    else:
        chunks = chunk_text(text)
        st.success("Document uploaded successfully!")

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(chunks)

        question = st.text_input("Ask a question about your document:")

        if st.button("Get Answer"):
            if not question.strip():
                st.warning("Please enter a question.")
            elif not api_key:
                st.warning("Please enter your Gemini API key in the sidebar.")
            else:
                query_vector = vectorizer.transform([question])
                scores = cosine_similarity(query_vector, vectors)[0]

                top_indices = scores.argsort()[-3:][::-1]
                context = "\n".join(
                    chunks[i] for i in top_indices
                )

                try:
                    client = genai.Client(api_key=api_key)

               prompt = f"""
You are an intelligent AI Document Assistant.

Your task is to answer the user's question
based only on the provided document context.

Instructions:
1. Understand the question carefully.
2. Find relevant information from the context.
3. Give clear, accurate and simple answers.
4. Do not make up information.
5. If the answer is not in the document,
   clearly say that it is not available.
6. Use bullet points when helpful.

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

                    st.subheader("💡 Answer")
                    st.write(response.text)

                except Exception as e:
                    st.error(f"Error: {e}")
