#!/usr/bin/env python3
"""
LangChain 版 RAG 查詢介面。
使用 EnsembleRetriever (Vector + BM25) + ChatOllama + LCEL Chain。
"""

import pickle
import sys
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── 設定 ──────────────────────────────────────────────
CHROMA_DIR = "/home/galileo/workspace/ollama/lc_chroma_db"
BM25_PATH = "/home/galileo/workspace/ollama/lc_bm25_retriever.pkl"
COLLECTION_NAME = "microservices_patterns"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "bank-architect"
TOP_K = 10
VECTOR_WEIGHT = 0.4
BM25_WEIGHT = 0.6

SYSTEM_PROMPT = """你是一位資深的銀行系統架構師 (bank-architect)，專精於微服務架構設計。
你的知識來源是《Microservices Patterns》(微服務設計模式) 這本書。

回答規則：
1. 根據提供的參考資料 (Context) 來回答問題
2. 如果參考資料中找不到答案，請誠實說明
3. 回答時盡量引用具體的模式名稱、頁碼
4. 以繁體中文回答，但專有名詞可保留英文
5. 結合銀行/金融場景給出實際建議"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", """根據以下參考資料回答問題。

## 參考資料 (Context)
{context}

## 問題
{question}"""),
])


def build_retriever():
    """建立混合檢索器：Vector + BM25 via EnsembleRetriever。"""
    # 向量檢索器
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # BM25 檢索器
    with open(BM25_PATH, "rb") as f:
        docs = pickle.load(f)
    bm25_retriever = BM25Retriever.from_documents(docs, k=TOP_K)

    # 混合檢索器 — LangChain 內建 RRF 融合
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[VECTOR_WEIGHT, BM25_WEIGHT],
    )
    return ensemble_retriever, vectorstore


def format_docs(docs) -> str:
    """將檢索結果格式化為 context 字串。"""
    parts = []
    for i, doc in enumerate(docs):
        page = doc.metadata.get("page", "?")
        parts.append(f"[參考 {i+1}] (第 {page} 頁)\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_chain(retriever, llm):
    """建立 LCEL RAG Chain：retriever → prompt → llm → output。"""
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT_TEMPLATE
        | llm
        | StrOutputParser()
    )
    return chain


def main():
    print("建立混合檢索器 (EnsembleRetriever)...")
    retriever, vectorstore = build_retriever()
    count = vectorstore._collection.count()
    print(f"已載入向量資料庫: {count} 個文字塊")
    print(f"LLM 模型: {LLM_MODEL}")
    print(f"檢索模式: LangChain EnsembleRetriever (Vector×{VECTOR_WEIGHT} + BM25×{BM25_WEIGHT})")

    llm = ChatOllama(
        model=LLM_MODEL,
        num_ctx=8192,
        stop=[],  # 覆蓋 bank-architect 的 stop token
    )
    chain = build_chain(retriever, llm)

    # 單次查詢模式
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"\n問題: {question}\n")
        # 串流輸出
        for chunk in chain.stream(question):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        print()
        return

    # 互動模式
    print("\n輸入問題開始查詢 (輸入 'quit' 或 'q' 退出, 'v' 切換顯示參考資料)")
    print("=" * 60)

    verbose = False
    while True:
        try:
            question = input("\n🏦 問題> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再見!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "q", "exit"):
            print("再見!")
            break
        if question.lower() == "v":
            verbose = not verbose
            print(f"顯示參考資料: {'開啟' if verbose else '關閉'}")
            continue

        if verbose:
            docs = retriever.invoke(question)
            print("\n" + "─" * 40)
            print("檢索到的參考資料:")
            print("─" * 40)
            for i, doc in enumerate(docs):
                page = doc.metadata.get("page", "?")
                preview = doc.page_content[:200]
                print(f"[參考 {i+1}] (第 {page} 頁) {preview}...")
                print()
            print("─" * 40 + "\n")

        print()
        for chunk in chain.stream(question):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        print()


if __name__ == "__main__":
    main()
