

import os
from dotenv import load_dotenv

from langsmith import traceable  # <-- key import

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# --- LangSmith env (make sure these are set) ---
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=...
# LANGCHAIN_PROJECT=pdf_rag_demo

load_dotenv()
os.environ['LANGCHAIN_PROJECT'] = 'RAG Chatbot'

PDF_PATH = "islr.pdf"  # change to your file

# ---------- traced setup steps ----------
@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    return loader.load()  # list[Document]


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)


@traceable(name="build_vectorstore")
# @traceable(name="build_vectorstore",tags =['embedding','vectorstore'],metadata=('embedding-model'=>'sentence-transformers/all-MiniLM-L6-v2',dimensions ))
def build_vectorstore(splits):
    emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

    vs = FAISS.from_documents(
        documents=splits,
        embedding=emb
    )

    return vs


# You can also trace a “setup” umbrella span if you want:
@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
    print(f"Loading '{pdf_path}'...")
    docs = load_pdf(pdf_path)
    print(f"Loaded {len(docs)} pages. Splitting into chunks...")
    splits = split_documents(docs)
    print(f"Created {len(splits)} chunks. Building vectorstore...")
    vs = build_vectorstore(splits)
    print("Vectorstore ready!")
    return vs


# ---------- pipeline ----------
 

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


if __name__ == "__main__":
    # Build the index under traced setup
    vectorstore = setup_pipeline(PDF_PATH)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    parallel = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    chain = parallel | prompt | llm | StrOutputParser()

    # ---------- run a query (also traced) ----------
    print("\nPDF RAG ready. Ask a question (press Enter for default, or Ctrl+C to exit).")
    try:
        q = input("\nQ: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nExiting.")
        exit(0)

    if not q:
        q = "What is statistical learning?"
        print(f"Using default question: '{q}'")

    config = {
        "run_name": "pdf_rag_query"
    }

    ans = chain.invoke(q, config=config)
    print("\nA:", ans)
