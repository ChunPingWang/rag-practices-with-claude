#!/usr/bin/env python3
"""
LangChain 版 RAG 資料庫建置工具。
使用 LangChain 的 Document Loaders、Text Splitters、Embeddings、VectorStores。
"""

import time
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
import pickle

# ── 設定 ──────────────────────────────────────────────
PDF_PATH = "/home/galileo/workspace/ollama/Microservices_Patterns_dual_Kimi+Qwen.pdf"
CHROMA_DIR = "/home/galileo/workspace/ollama/lc_chroma_db"
BM25_PATH = "/home/galileo/workspace/ollama/lc_bm25_retriever.pkl"
COLLECTION_NAME = "microservices_patterns"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200


def ingest():
    print("=" * 60)
    print("RAG 資料庫建置工具 (LangChain 版)")
    print("=" * 60)

    # 1. 載入 PDF — LangChain Document Loader
    print("\n[1/4] 載入 PDF (PyMuPDFLoader)...")
    loader = PyMuPDFLoader(PDF_PATH)
    raw_docs = loader.load()
    print(f"  載入 {len(raw_docs)} 頁")

    # 2. 切塊 — LangChain Text Splitter
    print("\n[2/4] 切割文字塊 (RecursiveCharacterTextSplitter)...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    docs = splitter.split_documents(raw_docs)
    # 加入頁碼前綴
    for doc in docs:
        page = doc.metadata.get("page", 0) + 1
        doc.page_content = f"[第 {page} 頁] {doc.page_content}"
        doc.metadata["page"] = page
    print(f"  切成 {len(docs)} 個文字塊 (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # 3. 向量化並存入 ChromaDB — LangChain Embeddings + VectorStore
    print(f"\n[3/4] 向量化並存入 ChromaDB (OllamaEmbeddings + Chroma)...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # 刪除舊的
    import shutil, os
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
        print(f"  已刪除舊的向量資料庫")

    t0 = time.time()
    # LangChain 的 Chroma.from_documents 一行搞定 embedding + 儲存
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )
    elapsed_vec = time.time() - t0
    print(f"  向量化完成，耗時 {elapsed_vec:.1f} 秒")

    # 4. 建立 BM25 Retriever — LangChain BM25Retriever
    print(f"\n[4/4] 建立 BM25 Retriever...")
    t0 = time.time()
    bm25_retriever = BM25Retriever.from_documents(docs, k=10)
    # 序列化 BM25 retriever 的文件（BM25Retriever 本身不易序列化，存文件即可）
    with open(BM25_PATH, "wb") as f:
        pickle.dump(docs, f)
    print(f"  BM25 文件快取完成，耗時 {time.time() - t0:.1f} 秒")

    elapsed_total = time.time() - (t0 - elapsed_vec)
    print(f"\n完成! 共處理 {len(docs)} 個文字塊")
    print(f"向量資料庫: {CHROMA_DIR}")
    print(f"BM25 快取: {BM25_PATH}")


if __name__ == "__main__":
    ingest()
