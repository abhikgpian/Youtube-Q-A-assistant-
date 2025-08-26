import streamlit as st
import os
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import tempfile
import pickle

# Page configuration
st.set_page_config(
    page_title="YouTube Video Q&A",
    page_icon="��",
    layout="wide"
)

# Title and description
st.title("🎥 YouTube Video Q&A System")
st.markdown("Ask questions about any YouTube video using AI-powered RAG pipeline")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key input
    google_api_key = st.text_input(
        "Google API Key", 
        type="password",
        help="Enter your Google API key for Gemini model"
    )
    
    # Model selection
    model_name = st.selectbox(
        "Model",
        ["gemini-1.5-flash-latest", "gemini-1.5-pro-latest"],
        help="Select the Gemini model to use"
    )
    
    # Chunk size configuration
    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk Overlap", 100, 500, 200, 50)
    
    # Number of retrieved documents
    k_docs = st.slider("Number of Retrieved Documents", 2, 10, 4)

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📹 Video Information")
    
    # Video ID input
    video_id = st.text_input(
        "YouTube Video ID",
        placeholder="e.g., Gfr50f6ZBvo",
        help="Enter only the video ID from the YouTube URL"
    )
    
    # Process button
    process_video = st.button("🔍 Process Video", type="primary")

with col2:
    st.header("❓ Ask Questions")
    
    # Query input
    query = st.text_area(
        "Your Question",
        placeholder="Ask anything about the video content...",
        height=100
    )
    
    # Ask button
    ask_question = st.button("🤖 Ask Question", type="secondary")

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'current_video_id' not in st.session_state:
    st.session_state.current_video_id = None
if 'llm' not in st.session_state:
    st.session_state.llm = None

# Function to process video
def process_video_transcript(video_id, chunk_size, chunk_overlap):
    """Process YouTube video transcript and create vector store"""
    
    try:
        with st.spinner("📥 Fetching video transcript..."):
            # Fetch transcript
            ytt_api = YouTubeTranscriptApi()
            fetched_transcript = ytt_api.fetch(video_id, languages=["en"])
            
            # Flatten to plain text
            transcript = " ".join(chunk.text for chunk in fetched_transcript)
            
            if not transcript.strip():
                st.error("No transcript content found for this video.")
                return None
            
            st.success(f"✅ Transcript loaded ({len(transcript)} characters)")
            
        with st.spinner("🔪 Splitting text into chunks..."):
            # Split text into chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, 
                chunk_overlap=chunk_overlap
            )
            chunks = splitter.create_documents([transcript])
            st.success(f"✅ Created {len(chunks)} text chunks")
            
        with st.spinner("🧠 Creating vector embeddings..."):
            # Create embeddings and vector store
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector_store = FAISS.from_documents(chunks, embeddings)
            st.success("✅ Vector store created successfully")
            
        return vector_store
        
    except TranscriptsDisabled:
        st.error("❌ No captions available for this video.")
        return None
    except Exception as e:
        st.error(f"❌ Error processing video: {str(e)}")
        return None

# Function to ask questions
def ask_question(query, vector_store, llm, k_docs):
    """Ask a question and get answer using RAG pipeline"""
    
    try:
        with st.spinner("🔍 Searching for relevant content..."):
            # Create retriever
            retriever = vector_store.as_retriever(
                search_type="similarity", 
                search_kwargs={"k": k_docs}
            )
            
            # Retrieve relevant documents
            retrieved_docs = retriever.invoke(query)
            
        with st.spinner("🤖 Generating answer..."):
            # Create prompt template
            prompt = PromptTemplate(
                template="""
                You are a helpful assistant that answers questions based on YouTube video transcripts.
                Answer ONLY from the provided transcript context.
                If the context is insufficient or doesn't contain the answer, just say you don't know.
                Be concise and accurate in your response.

                Context: {context}
                Question: {question}
                
                Answer:""",
                input_variables=['context', 'question']
            )
            
            # Format documents
            def format_docs(retrieved_docs):
                context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
                return context_text
            
            # Create chain
            parallel_chain = RunnableParallel({
                'context': retriever | RunnableLambda(format_docs),
                'question': RunnablePassthrough()
            })
            
            parser = StrOutputParser()
            main_chain = parallel_chain | prompt | llm | parser
            
            # Get answer
            answer = main_chain.invoke(query)
            
        return answer, retrieved_docs
        
    except Exception as e:
        st.error(f"❌ Error generating answer: {str(e)}")
        return None, None

# Main application logic
if process_video and video_id and google_api_key:
    if video_id != st.session_state.current_video_id:
        # Process new video
        vector_store = process_video_transcript(video_id, chunk_size, chunk_overlap)
        
        if vector_store:
            st.session_state.vector_store = vector_store
            st.session_state.current_video_id = video_id
            
            # Initialize LLM
            try:
                st.session_state.llm = ChatGoogleGenerativeAI(
                    model=model_name, 
                    google_api_key=google_api_key
                )
                st.success("✅ Video processed successfully! You can now ask questions.")
            except Exception as e:
                st.error(f"❌ Error initializing LLM: {str(e)}")
    else:
        st.info("ℹ️ Video already processed. You can ask questions!")

elif process_video and not video_id:
    st.warning("⚠️ Please enter a video ID")
elif process_video and not google_api_key:
    st.warning("⚠️ Please enter your Google API key")

# Ask questions
if ask_question and query and st.session_state.vector_store and st.session_state.llm:
    st.header("💬 Answer")
    
    answer, retrieved_docs = ask_question(
        query, 
        st.session_state.vector_store, 
        st.session_state.llm,
        k_docs
    )
    
    if answer:
        st.markdown("### 🤖 AI Response")
        st.write(answer)
        
        # Show retrieved context
        with st.expander("📄 Retrieved Context"):
            for i, doc in enumerate(retrieved_docs, 1):
                st.markdown(f"**Document {i}:**")
                st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                st.divider()

elif ask_question and not query:
    st.warning("⚠️ Please enter a question")
elif ask_question and not st.session_state.vector_store:
    st.warning("⚠️ Please process a video first")
elif ask_question and not st.session_state.llm:
    st.warning("⚠️ Please provide a valid Google API key")

# Display current status
if st.session_state.current_video_id:
    st.sidebar.success(f"✅ Current video: {st.session_state.current_video_id}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Built with Streamlit, LangChain, and Google Gemini</p>
</div>
""", unsafe_allow_html=True)