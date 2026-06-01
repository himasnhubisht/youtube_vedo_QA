from youtube_transcript_api import YouTubeTranscriptApi

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

load_dotenv()

# =========================
# STEP 1: LOAD TRANSCRIPT
# =========================
video_id = "s7aOJYueEtI"

transcript = YouTubeTranscriptApi().fetch(video_id)
text = " ".join([t.text for t in transcript])

# =========================
# STEP 2: CHUNK TEXT
# =========================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = splitter.create_documents([text])

# =========================
# STEP 3: EMBEDDINGS + FAISS
# =========================
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = FAISS.from_documents(docs, embeddings)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# =========================
# STEP 4: LLM
# =========================
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

# =========================
# STEP 5: FORMAT DOCS
# =========================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# =========================
# STEP 6: PROMPT
# =========================
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Answer ONLY using the provided transcript context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
""")

# =========================
# STEP 7: CLEAN PIPELINE (NO BUGS)
# =========================
def get_context(x):
    question = x["question"]
    docs = retriever.invoke(question)
    return format_docs(docs)

def get_question(x):
    return x["question"]

chain = (
    {
        "context": RunnableLambda(get_context),
        "question": RunnableLambda(get_question)
    }
    | prompt
    | llm
    | StrOutputParser()
)

# =========================
# STEP 8: RUN QUERY
# =========================
user_input=input("ask any question about the video ?")
response = chain.invoke({
    "question": user_input
})

print("\nANSWER:\n", response)