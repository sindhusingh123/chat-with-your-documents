📚 AI-Powered Document Assistant

An intelligent document assistant built using Python, Streamlit, Google Gemini API, and Retrieval-Augmented Generation (RAG).

🚀 Project Overview

This application allows users to upload PDF or TXT documents, ask questions about their content, and generate AI-powered summaries.

✨ Features

- PDF and TXT document upload
- Automatic text extraction
- Text chunking
- TF-IDF-based document retrieval
- Cosine similarity search
- Gemini AI question answering
- Automatic document summarization
- Retrieved source sections

🛠️ Technologies Used

- Python
- Streamlit
- Google Gemini API
- PyPDF
- Scikit-learn

🏗️ Architecture

The application follows this workflow:

User → Streamlit → Document Processing → Text Chunking → TF-IDF Retrieval → Gemini API → AI Response

See "ARCHITECTURE.md" (ARCHITECTURE.md) for detailed documentation.

▶️ Run Locally

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

Enter your Gemini API key in the application settings.

🌐 Live Application

Add your deployed Streamlit application URL here.

👩‍💻 Developer

Sindhu

📌 Conclusion

This project demonstrates the integration of document processing, information retrieval, and generative AI to create an intelligent document assistant.

#Python #GenerativeAI #GeminiAI #Streamlit #RAG #ArtificialIntelligence
