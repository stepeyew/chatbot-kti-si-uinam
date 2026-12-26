# 📚 Chatbot Asisten Penulisan KTI — Prodi Sistem Informasi UINAM

Proyek Capstone Mata Kuliah Kecerdasan Buatan (MK55) — Program Studi Sistem Informasi, Fakultas Sains dan Teknologi, UIN Alauddin Makassar.

## Deskripsi Proyek
Aplikasi ini adalah asisten virtual berbasis **Retrieval-Augmented Generation (RAG)** yang membantu mahasiswa memahami aturan tata tulis, format margin, kutipan, transliterasi Arab-Latin, serta sistematika penyusunan skripsi berdasarkan **Pedoman KTI UIN Alauddin 2023** dan **Template KTI Sistem Informasi**.

## Teknologi yang Digunakan
- **LLM:** Google Gemini 1.5 Flash (`gemini-1.5-flash`)
- **Embedding:** Google `text-embedding-004`
- **Vector Database:** ChromaDB
- **Orchestration:** LangChain
- **Frontend:** Streamlit

## Cara Menjalankan Aplikasi (Reproducibility)
1. Clone repositori ini:
   ```bash
   git clone https://github.com[username]/[nama-repo].git
   cd [nama-repo]
   ```
2. Install seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Salin `.env.example` menjadi `.env` dan isi dengan API Key Gemini Anda:
   ```bash
   cp .env.example .env
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
