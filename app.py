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

@st.cache_resource
def init_rag_components():
    # 1. Memuat dokumen PDF dari folder /data
    loader = PyPDFDirectoryLoader("data")
    docs = loader.load()
    
    # 2. Pemecahan teks (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # 3. Hybrid Retrieval (BM25 Keyword + ChromaDB Vector) tanpa EnsembleRetriever lama
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    bm25_retriever = BM25Retriever.from_documents(splits)
    bm25_retriever.k = 4
    
    # 4. Otomatis mendeteksi model Gemini yang aktif
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    available_models = [m.name.replace("models/", "") for m in client.models.list()]
    
    preferred_models = [
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    selected_model = next((m for m in preferred_models if m in available_models), available_models[0])
    
    llm = ChatGoogleGenerativeAI(model=selected_model, temperature=0.2)
    system_prompt = (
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
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    chain = prompt | llm | StrOutputParser()
    return bm25_retriever, vector_retriever, chain

def hybrid_search(query, bm25_ret, vec_ret):
    bm25_docs = bm25_ret.invoke(query)
    vec_docs = vec_ret.invoke(query)
    
    # Gabungkan hasil tanpa duplikasi halaman/teks
    seen = set()
    combined = []
    for doc in bm25_docs + vec_docs:
        key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:100])
        if key not in seen:
            seen.add(key)
            combined.append(doc)
    return combined[:6]

if not os.path.exists("data") or not os.listdir("data"):
    st.error("Folder `data/` kosong. Masukkan file `Pedoman KTI UIN Alauddin 2023.pdf` dan `Template KTI Sistem Informasi.pdf`.")
    st.stop()

bm25_retriever, vector_retriever, chain = init_rag_components()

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
            
            retrieved_docs = hybrid_search(user_query, bm25_retriever, vector_retriever)
            context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            
            answer = chain.invoke({"context": context_text, "input": user_query})
            latency = round(time.time() - start_time, 2)
            
            sources = sorted(set([
                f"{os.path.basename(doc.metadata.get('source', ''))} (Hal. {doc.metadata.get('page', 0) + 1})" 
                for doc in retrieved_docs
            ]))
            
            full_response = f"{answer}\n\n---\n**📄 Sumber:** {', '.join(sources)} | **⏱️ Latensi:** {latency} detik"
            st.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
