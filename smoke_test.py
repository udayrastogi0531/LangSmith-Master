"""
Final verification smoke test -- all phases.
Run with: myenv/Scripts/python.exe smoke_test.py
"""
import sys, os, time

print(f"Python  : {sys.version}")
print(f"Exe     : {sys.executable}")
print()

results = []

def check(label, fn):
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        msg = f"[PASS] {label} ({elapsed:.1f}s)" + (f"  ->  {result}" if result else "")
        print(msg)
        results.append((label, True, ""))
    except Exception as e:
        elapsed = time.time() - t0
        msg = f"[FAIL] {label} ({elapsed:.1f}s)  ->  {type(e).__name__}: {e}"
        print(msg)
        results.append((label, False, str(e)))

# ── 1. All key imports ────────────────────────────────────────────────────────
print("=== PHASE 1: Imports ===")
check("python-dotenv",          lambda: __import__("dotenv").__file__)
check("langsmith",              lambda: __import__("langsmith").__version__)
check("langchain_core",         lambda: __import__("langchain_core").__version__)
check("langchain_groq",         lambda: __import__("langchain_groq").__version__)
check("langchain_community",    lambda: __import__("langchain_community").__version__)
check("langchain_huggingface",  lambda: __import__("langchain_huggingface").__file__)
check("langgraph",              lambda: __import__("importlib.metadata", fromlist=["version"]).version("langgraph"))
check("faiss-cpu",              lambda: __import__("faiss").__version__)
check("pypdf",                  lambda: __import__("pypdf").__version__)
check("sentence-transformers",  lambda: __import__("sentence_transformers").__version__)
check("torch",                  lambda: __import__("torch").__version__)

print()
print("=== PHASE 2: Environment Variables ===")
from dotenv import load_dotenv
load_dotenv()

def env_check(key):
    v = os.getenv(key)
    if not v:
        raise ValueError(f"{key} not set in .env")
    return "SET (hidden)"

check("GROQ_API_KEY",           lambda: env_check("GROQ_API_KEY"))
check("LANGCHAIN_TRACING_V2",   lambda: os.getenv("LANGCHAIN_TRACING_V2", "NOT SET"))
check("LANGCHAIN_PROJECT",      lambda: os.getenv("LANGCHAIN_PROJECT", "NOT SET"))
check("LANGCHAIN_API_KEY",      lambda: env_check("LANGCHAIN_API_KEY"))

print()
print("=== PHASE 3: LangChain Component Imports ===")
check("PyPDFLoader",            lambda: [__import__("langchain_community.document_loaders", fromlist=["PyPDFLoader"]).PyPDFLoader][0].__name__)
check("RecursiveCharacterTextSplitter", lambda: [__import__("langchain_text_splitters", fromlist=["RecursiveCharacterTextSplitter"]).RecursiveCharacterTextSplitter][0].__name__)
check("HuggingFaceEmbeddings",  lambda: [__import__("langchain_huggingface", fromlist=["HuggingFaceEmbeddings"]).HuggingFaceEmbeddings][0].__name__)
check("ChatGroq",               lambda: [__import__("langchain_groq", fromlist=["ChatGroq"]).ChatGroq][0].__name__)
check("FAISS vectorstore",      lambda: [__import__("langchain_community.vectorstores", fromlist=["FAISS"]).FAISS][0].__name__)
check("ChatPromptTemplate",     lambda: [__import__("langchain_core.prompts", fromlist=["ChatPromptTemplate"]).ChatPromptTemplate][0].__name__)
check("RunnableParallel",       lambda: [__import__("langchain_core.runnables", fromlist=["RunnableParallel"]).RunnableParallel][0].__name__)
check("StrOutputParser",        lambda: [__import__("langchain_core.output_parsers", fromlist=["StrOutputParser"]).StrOutputParser][0].__name__)
check("traceable",              lambda: str(__import__("langsmith", fromlist=["traceable"]).traceable))

print()
print("=== PHASE 4: Live Groq LLM Call ===")
from langchain_groq import ChatGroq
def test_groq():
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    r = llm.invoke("Reply with exactly one word: Hello")
    return r.content[:60]
check("Groq openai/gpt-oss-120b", test_groq)

def test_groq_qwen():
    llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)
    r = llm.invoke("Reply with exactly one word: Hello")
    return r.content[:60]
check("Groq qwen/qwen3.8-27b",  test_groq_qwen)

print()
print("=== PHASE 5: FAISS Cached Index Retrieval ===")
from pathlib import Path
INDEX_ROOT = Path(".indices")

def test_faiss_load():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    dirs = [d for d in INDEX_ROOT.iterdir() if d.is_dir() and (d / "index.faiss").exists()]
    if not dirs:
        return "No cached index found -- run 3_rag_v4.py first to build one"
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vs = FAISS.load_local(str(dirs[0]), emb, allow_dangerous_deserialization=True)
    docs = vs.similarity_search("supervised learning", k=2)
    return f"Retrieved {len(docs)} chunks. First 80 chars: {docs[0].page_content[:80]!r}"

check("FAISS load + similarity search", test_faiss_load)

print()
print("=== PHASE 6: LangSmith API Connectivity ===")
def test_langsmith():
    from langsmith import Client
    c = Client()
    projs = list(c.list_projects(limit=1))
    return f"Connected OK. API: {c.api_url}. Projects visible: {len(projs)}"
check("LangSmith API",          test_langsmith)

print()
print("=== PHASE 7: Syntax Check — All Project Files ===")
import py_compile, traceback as tb
for fname in ["1_simple_llm_call.py","2_sequential_chain.py",
              "3_rag_v1.py","3_rag_v2.py","3_rag_v3.py","3_rag_v4.py",
              "4_agent.py","5_langgraph.py"]:
    def _check(f=fname):
        py_compile.compile(f, doraise=True)
        return "OK"
    check(f"Syntax: {fname}", _check)

print()
print("=" * 60)
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
print(f"TOTAL: {passed} passed, {failed} failed out of {len(results)}")
if failed:
    print("\nFailed checks:")
    for label, ok, err in results:
        if not ok:
            print(f"  - {label}: {err}")
print("=" * 60)
