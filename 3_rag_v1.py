import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # replaces OpenAIEmbeddings (Groq has no embeddings API)
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
os.environ.setdefault("LANGCHAIN_PROJECT", "RAG Chatbot")

PDF_PATH = "islr.pdf"  # <-- change to your PDF filename

# 1) Load PDF
print(f"Loading '{PDF_PATH}'...")
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()  # one Document per page
print(f"Loaded {len(docs)} pages.")

# 2) Chunk
print("Splitting document into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
splits = splitter.split_documents(docs)
print(f"Created {len(splits)} chunks.")

# 3) Embed + index
# emb = OpenAIEmbeddings(model="text-embedding-3-small")
# vs = FAISS.from_documents(splits, emb)
# retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
# 3) Create embeddings
# --------------------------------------------------
# Groq does NOT provide embeddings.
# So we use a local HuggingFace embedding model.

emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4) Create FAISS vector database
# --------------------------------------------------
print("Generating embeddings and building FAISS vectorstore (first time takes ~1-2 min)...")
vs = FAISS.from_documents(
    splits,
    emb
)
print("Vectorstore ready!")

retriever = vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# 5) Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# 6) Chain
llm = ChatGroq(
    model="openai/gpt-oss-120b",   # llama-3.3-70b-versatile not available on this account
    temperature=0
)

def format_docs(docs): return "\n\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()

# 7) Ask questions
print("\nPDF RAG ready. Ask a question (press Enter for default, or Ctrl+C to exit).")
try:
    q = input("\nQ: ").strip()
except (KeyboardInterrupt, EOFError):
    print("\nExiting.")
    exit(0)

if not q:
    q = "What is statistical learning?"
    print(f"Using default question: '{q}'")

ans = chain.invoke(q)
print("\nA:", ans)
