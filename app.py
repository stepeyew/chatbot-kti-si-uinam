import os
import time
import streamlit as st
from dotenv import load_dotenv
from google import genai
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.set_page_config(page_title="Asisten KTI SI UINAM", page_icon="📚", layout="centered")
st.title("📚 Asisten Penulisan Karya Tulis Ilmiah (KTI)")
st.caption("Program Studi Sistem Informasi • UIN Alauddin Makassar (Berbasis Hybrid RAG & Gemini)")

with st.sidebar:
    st.header("Tentang Aplikasi")
    st.info(
        "Chatbot ini membantu mahasiswa memahami aturan tata tulis, sitasi, "
        "transliterasi, dan sistematika skripsi berdasarkan **Pedoman KTI UIN Alauddin 2023** "
        "dan **Template KTI Sistem Informasi**."
    )
    if st.button("Hapus Riwayat Chat"):
        st.session_state.messages = []
        st.rerun()

SYSTEM_PROMPT = (
    "Anda adalah Asisten Penulisan Karya Tulis Ilmiah (KTI) resmi Program Studi Sistem Informasi "
    "UIN Alauddin Makassar. Jawab pertanyaan mahasiswa HANYA berdasarkan konteks dokumen Pedoman KTI "
    "UIN Alauddin 2023 dan Template KTI Sistem Informasi berikut.\n"
    "Aturan Ketat:\n"
    "1. Jika jawaban tidak ditemukan di dalam konteks, katakan dengan sopan bahwa informasi tersebut "
    "tidak tercantum dalam Pedoman KTI maupun Template KTI Prodi.\n"
    "2. Jika mahasiswa meminta Anda menuliskan isi naskah bab skripsi mereka secara otomatis, "
    "tolak dengan sopan demi menjaga integritas akademik (anti-plagiarisme) dan berikan panduan aturan penulisannya saja.\n"
    "3. Dilarang mengarang jawaban di luar konteks.\n\n"
    "Konteks:\n{context}"
)

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{input}"),
])

@st.cache_resource
def init_rag_components():
    # 1. Memuat dokumen PDF dari folder /data
    loader = PyPDFDirectoryLoader("data")
    docs = loader.load()
    
    # 2. Pemecahan teks (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # Pisahkan chunk berdasarkan dokumen agar pencarian berimbang
    pedoman_splits = [d for d in splits if "Pedoman" in d.metadata.get("source", "")]
    template_splits = [d for d in splits if "Template" in d.metadata.get("source", "")]
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    
    # Retriever khusus Pedoman KTI 2023
    vec_pedoman = Chroma.from_documents(documents=pedoman_splits, embedding=embeddings, collection_name="pedoman").as_retriever(search_kwargs={"k": 2})
    bm25_pedoman = BM25Retriever.from_documents(pedoman_splits)
    bm25_pedoman.k = 2
    
    # Retriever khusus Template KTI Sistem Informasi
    vec_template = Chroma.from_documents(documents=template_splits, embedding=embeddings, collection_name="template").as_retriever(search_kwargs={"k": 2})
    bm25_template = BM25Retriever.from_documents(template_splits)
    bm25_template.k = 2
    
    # 4. Otomatis mengambil model Gemini yang mendukung generateContent di API Key kamu
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    flash_models = [
        m.name.replace("models/", "")
        for m in client.models.list()
        if "flash" in m.name.lower() and "tts" not in m.name.lower() and "image" not in m.name.lower()
    ]
    
    selected_model = flash_models[0] if flash_models else "gemini-2.5-flash"
    backup_model = flash_models[1] if len(flash_models) > 1 else selected_model
    
    llm = ChatGoogleGenerativeAI(model=selected_model, temperature=0.2)
    chain = PROMPT_TEMPLATE | llm | StrOutputParser()
    return (bm25_pedoman, vec_pedoman, bm25_template, vec_template), chain, backup_model

def hybrid_search(query, retrievers):
    bm25_pedoman, vec_pedoman, bm25_template, vec_template = retrievers
    
    raw_docs = (
        bm25_pedoman.invoke(query) + 
        vec_pedoman.invoke(query) + 
        bm25_template.invoke(query) + 
        vec_template.invoke(query)
    )
    
    seen = set()
    combined = []
    for doc in raw_docs:
        key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:100])
        if key not in seen:
            seen.add(key)
            combined.append(doc)
    return combined[:6]

if not os.path.exists("data") or not os.listdir("data"):
    st.error("Folder `data/` kosong. Masukkan file `Pedoman KTI UIN Alauddin 2023.pdf` dan `Template KTI Sistem Informasi.pdf`.")
    st.stop()

retrievers, chain, backup_model = init_rag_components()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input("Tanyakan aturan margin, font, sitasi, transliterasi, atau sistematika bab..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Menelusuri Pedoman KTI..."):
            start_time = time.time()
            
            retrieved_docs = hybrid_search(user_query, retrievers)
            context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            
            try:
                answer = chain.invoke({"context": context_text, "input": user_query})
            except Exception:
                fallback_llm = ChatGoogleGenerativeAI(model=backup_model, temperature=0.2)
                fallback_chain = PROMPT_TEMPLATE | fallback_llm | StrOutputParser()
                answer = fallback_chain.invoke({"context": context_text, "input": user_query})
                
            latency = round(time.time() - start_time, 2)
            
            sources = sorted(set([
                f"{os.path.basename(doc.metadata.get('source', ''))} (Hal. {doc.metadata.get('page', 0) + 1})" 
                for doc in retrieved_docs
            ]))
            
            full_response = f"{answer}\n\n---\n**📄 Sumber:** {', '.join(sources)} | **⏱️ Latensi:** {latency} detik"
            st.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
