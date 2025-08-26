![alt text](image.png)

# 🎥 YouTube RAG Q&A System

A powerful Question-Answering system for YouTube videos using Retrieval-Augmented Generation (RAG) with Streamlit interface. Ask questions about any YouTube video and get AI-powered answers based on the video's transcript.

## ✨ Features

- **🎯 Video Processing**: Extract and process YouTube video transcripts automatically
- **🧠 AI-Powered Q&A**: Get intelligent answers using Google's Gemini model
- **🔍 Smart Retrieval**: FAISS vector search for relevant context
- **💻 Streamlit Interface**: Beautiful, interactive web application
- **⚙️ Configurable**: Adjustable chunk sizes, overlap, and retrieval parameters
- **📄 Context Display**: See the source context used for answers
- **🔄 Session Management**: Process once, ask multiple questions

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Google API Key for Gemini model
- YouTube video ID

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/probot-123/ai-youtube-video-assistant.git
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**

   ```bash
   streamlit run streamlit_app.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:8501`

## 📝 How to Use

### 1. Get Your Google API Key

- Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
- Create a new API key
- Copy the key for use in the app

### 2. Find YouTube Video ID

- Open any YouTube video
- Copy the ID from the URL: `https://www.youtube.com/watch?v=**VIDEO_ID**`
- Example: For `https://www.youtube.com/watch?v=Gfr50f6ZBvo`, the ID is `Gfr50f6ZBvo`

### 3. Use the Application

1. **Enter Video ID**: Paste the YouTube video ID
2. **Add API Key**: Enter your Google API key in the sidebar
3. **Process Video**: Click "Process Video" to fetch and index the transcript
4. **Ask Questions**: Type your questions and get AI-powered answers

## 🛠️ Configuration Options

### Sidebar Settings

- **Google API Key**: Your Gemini model access key
- **Model Selection**: Choose between Gemini 1.5 Flash or Pro
- **Chunk Size**: Text splitting size (500-2000 characters)
- **Chunk Overlap**: Overlap between chunks (100-500 characters)
- **Retrieved Documents**: Number of context documents (2-10)

## 📁 Project Structure

```
/
├── streamlit_app.py          # Main Streamlit application
├── rag_using_langchain.py   # Core RAG pipeline implementation
├── requirements.txt          # Python dependencies
├── README.md                # This file
└── .gitignore              # Git ignore rules
```

## 🔧 Technical Architecture

### RAG Pipeline Components

1. **Document Ingestion**

   - YouTube transcript extraction using `youtube-transcript-api`
   - Text preprocessing and cleaning

2. **Text Splitting**

   - Recursive character text splitter
   - Configurable chunk size and overlap

3. **Embedding Generation**

   - HuggingFace embeddings (`all-MiniLM-L6-v2`)
   - FAISS vector store for efficient similarity search

4. **Retrieval**

   - Similarity-based document retrieval
   - Configurable number of retrieved documents

5. **Generation**
   - Google Gemini model for answer generation
   - Prompt engineering for context-aware responses

### Technologies Used

- **Streamlit**: Web application framework
- **LangChain**: RAG pipeline orchestration
- **FAISS**: Vector similarity search
- **HuggingFace**: Text embeddings
- **Google Gemini**: Large language model
- **YouTube Transcript API**: Video transcript extraction

