#!/usr/bin/env python3
"""
LangChain 版 RAG 評估腳本。
使用 EnsembleRetriever 進行混合檢索評估。
"""

import json
import pickle
import sys
import urllib.request
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever

# ── 設定 ──────────────────────────────────────────────
CHROMA_DIR = "/home/galileo/workspace/ollama/lc_chroma_db"
BM25_PATH = "/home/galileo/workspace/ollama/lc_bm25_retriever.pkl"
COLLECTION_NAME = "microservices_patterns"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "bank-architect"
TOP_K = 10
VECTOR_WEIGHT = 0.4
BM25_WEIGHT = 0.6

# ── Golden QA Set (與手寫版共用) ──────────────────────
GOLDEN_QA = [
    {
        "id": 1,
        "question": "Saga 模式是什麼？它如何解決微服務中的分散式交易問題？",
        "expected_keywords": ["saga", "compensating transaction", "補償交易", "local transaction", "本地交易"],
    },
    {
        "id": 2,
        "question": "Circuit Breaker（斷路器）模式的用途是什麼？",
        "expected_keywords": ["circuit breaker", "斷路器", "half-open", "半開", "threshold"],
    },
    {
        "id": 3,
        "question": "「按業務能力分解」(Decompose by business capability) 模式如何運作？",
        "expected_keywords": ["business capability", "業務能力", "decompose by business", "按業務能力分解"],
    },
    {
        "id": 4,
        "question": "API Gateway 模式的主要功能與優缺點？",
        "expected_keywords": ["api gateway", "API 閘道", "request routing", "請求路由", "protocol translation"],
    },
    {
        "id": 5,
        "question": "CQRS (Command Query Responsibility Segregation) 模式的動機與運作方式？",
        "expected_keywords": ["cqrs", "command query responsibility segregation", "命令查詢職責分離", "read-only view", "唯讀視圖"],
    },
    {
        "id": 6,
        "question": "微服務中的訊息傳遞 (Messaging) 有哪幾種訊息類型？",
        "expected_keywords": ["document", "command", "event", "文件", "命令", "事件", "message type", "訊息類型"],
    },
    {
        "id": 7,
        "question": "什麼是 Strangler Application 模式？如何用它從單體式架構遷移到微服務？",
        "expected_keywords": ["strangler", "絞殺者", "migration", "遷移", "monolith", "單體"],
    },
    {
        "id": 8,
        "question": "API Composition 模式的三個缺點是什麼？",
        "expected_keywords": ["api composition", "API 組合", "increased overhead", "reduced availability", "data consistency", "增加的負擔", "可用性降低", "資料一致性"],
    },
    {
        "id": 9,
        "question": "在微服務架構中，服務發現 (Service Discovery) 有哪幾種模式？",
        "expected_keywords": ["service discovery", "服務發現", "service registry", "服務註冊", "3rd party registration", "client-side discovery", "server-side discovery"],
    },
    {
        "id": 10,
        "question": "Event Sourcing（事件溯源）模式的核心概念是什麼？",
        "expected_keywords": ["event sourcing", "事件溯源", "event store", "事件存儲", "aggregate", "聚合", "replay", "重播"],
    },
    {
        "id": 11,
        "question": "按子領域分解 (Decompose by subdomain) 模式與 DDD 有什麼關係？",
        "expected_keywords": ["subdomain", "子領域", "domain-driven design", "領域驅動設計", "bounded context", "限界上下文"],
    },
    {
        "id": 12,
        "question": "訊息通道 (Message Channel) 有哪兩種類型？各自的用途？",
        "expected_keywords": ["point-to-point", "點對點", "publish-subscribe", "發布-訂閱", "發佈-訂閱", "message channel", "訊息通道"],
    },
]


def build_retriever():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    with open(BM25_PATH, "rb") as f:
        docs = pickle.load(f)
    bm25_retriever = BM25Retriever.from_documents(docs, k=TOP_K)

    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[VECTOR_WEIGHT, BM25_WEIGHT],
    )


def _chunk_matches_keywords(text: str, keywords: list[str]) -> bool:
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def eval_retrieval(qa: dict, docs) -> dict:
    keywords = qa["expected_keywords"]
    chunk_hits = [_chunk_matches_keywords(doc.page_content, keywords) for doc in docs]

    hit = any(chunk_hits)
    mrr = 0.0
    for rank, is_hit in enumerate(chunk_hits, 1):
        if is_hit:
            mrr = 1.0 / rank
            break

    hits_count = sum(chunk_hits)
    precision = hits_count / len(docs) if docs else 0
    hit_pages = [doc.metadata.get("page", 0) for doc, h in zip(docs, chunk_hits) if h]

    return {
        "hit": hit,
        "mrr": mrr,
        "precision": precision,
        "hit_pages": hit_pages,
    }


def run_eval():
    print("=" * 70)
    print("RAG 評估報告 (LangChain 版)")
    print("=" * 70)

    retriever = build_retriever()
    print(f"檢索模式: EnsembleRetriever (Vector×{VECTOR_WEIGHT} + BM25×{BM25_WEIGHT})")
    print(f"TOP_K={TOP_K} | 測試題數: {len(GOLDEN_QA)}")
    print()

    results = []
    for qa in GOLDEN_QA:
        qid = qa["id"]
        question = qa["question"]
        print(f"─── 題 {qid:2d} ───────────────────────────────────────")
        print(f"  Q: {question}")

        docs = retriever.invoke(question)
        ret_eval = eval_retrieval(qa, docs)
        results.append(ret_eval)

        hit_str = "HIT" if ret_eval["hit"] else "MISS"
        print(f"  檢索: {hit_str} | MRR={ret_eval['mrr']:.2f} | "
              f"Precision={ret_eval['precision']:.2f}")
        if ret_eval["hit_pages"]:
            print(f"  命中頁碼: {ret_eval['hit_pages']}")
        else:
            pages = [doc.metadata.get("page", 0) for doc in docs[:5]]
            print(f"  未命中! 檢索到頁碼: {pages}")
            print(f"  期望關鍵詞: {qa['expected_keywords'][:3]}...")
        print()

    # 彙總
    n = len(results)
    hit_rate = sum(r["hit"] for r in results) / n
    avg_mrr = sum(r["mrr"] for r in results) / n
    avg_precision = sum(r["precision"] for r in results) / n

    print("=" * 70)
    print("彙總結果")
    print("=" * 70)
    print(f"\n[檢索品質] (TOP_K={TOP_K}, {n} 題)")
    print(f"  Hit Rate@{TOP_K}     : {hit_rate:.1%}  ({sum(r['hit'] for r in results)}/{n})")
    print(f"  MRR@{TOP_K}          : {avg_mrr:.3f}")
    print(f"  Precision@{TOP_K}    : {avg_precision:.3f}")

    print(f"\n{'─'*70}")
    print(f"{'題號':>4} {'Hit':>4} {'MRR':>6} {'Prec':>6}")
    print(f"{'─'*70}")
    for i, qa in enumerate(GOLDEN_QA):
        r = results[i]
        print(f"{qa['id']:4d} {'Y' if r['hit'] else 'N':>4} {r['mrr']:6.2f} {r['precision']:6.2f}")
    print(f"{'─'*70}")
    print("完成!")


if __name__ == "__main__":
    run_eval()
