import os
import re
import streamlit as st

os.environ["OPENAI_API_KEY"] = ""
os.environ["OPENAI_API_BASE"] = "https://openrouter.ai/api/v1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings

def extract_video_id(url_or_id: str) -> str:
    if "youtube.com" in url_or_id or "youtu.be" in url_or_id:
        match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11})", url_or_id)
        if not match:
            raise ValueError("Invalid YouTube URL")
        return match.group(1)
    return url_or_id


def load_transcript(video_url_or_id: str) -> str:
    video_id = extract_video_id(video_url_or_id)
    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
        return " ".join(chunk.text for chunk in transcript_list)
    except TranscriptsDisabled:
        raise RuntimeError("No captions available for this video")


def build_vector_store(transcript: str) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    documents = splitter.create_documents([transcript])
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(documents, embeddings)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def format_history(history):
    return "\n\n".join(
        f"User: {q}\nAssistant: {a}" for q, a in history
    )


st.set_page_config(page_title="YouTube RAG Chatbot", layout="centered")
st.title("YouTube Video Question Answering System")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

MAX_TURNS = 3

st.sidebar.header("Video Input")

video_input = st.sidebar.text_input(
    "YouTube video URL or ID",
    placeholder="https://www.youtube.com/watch?v=Gfr50f6ZBvo"
)

if st.sidebar.button("Load Video"):
    with st.spinner("Loading transcript and building index..."):
        try:
            transcript = load_transcript(video_input)
            st.session_state.vector_store = build_vector_store(transcript)
            st.session_state.chat_history.clear()
            st.sidebar.success("Video loaded successfully")
        except Exception as e:
            st.sidebar.error(str(e))

if st.sidebar.button("Reset Chat"):
    st.session_state.chat_history.clear()

if st.session_state.vector_store is None:
    st.info("Please load a YouTube video to begin.")
    st.stop()


retriever = st.session_state.vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    temperature=0.2
)


prompt = PromptTemplate(
    template="""
You are a helpful assistant.
Answer ONLY using the provided transcript context.
If the context is insufficient, respond with:
"Sorry, the context is insufficient."

Chat history:
{chat_history}

Context:
{context}

Question: {question}
""",
    input_variables=["context", "question", "chat_history"]
)

chain = (
    RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
        "chat_history": RunnableLambda(
            lambda _: format_history(st.session_state.get("chat_history", []))
        ),
    })
    | prompt
    | llm
    | StrOutputParser()
)


for q, a in st.session_state.chat_history:
    st.chat_message("user").write(q)
    st.chat_message("assistant").write(a)

user_question = st.chat_input("Ask a question about the video")

if user_question:
    st.chat_message("user").write(user_question)

    with st.spinner("Generating response..."):
        answer = chain.invoke(user_question)

    st.chat_message("assistant").write(answer)

    st.session_state.chat_history.append((user_question, answer))
    if len(st.session_state.chat_history) > MAX_TURNS:
        st.session_state.chat_history.pop(0)
