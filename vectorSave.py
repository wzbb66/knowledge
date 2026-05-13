import os
import logging
import json
import uuid
from datetime import datetime
from typing import List, Optional, Dict
from openai import OpenAI
import chromadb
import jieba
from dotenv import load_dotenv

from utils.document_processor import split_pdf_with_headings

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Embedding 模型配置
EMBEDDING_CONFIGS = {
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.getenv("DASHSCOPE_API_KEY", ""),
        "model": "text-embedding-v1",
    },
    "openai": {
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "model": "text-embedding-3-small",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "model": "bge-m3:latest",
    },
}

llmType = os.getenv("EMBEDDING_LLM_TYPE", "qwen")

# 默认配置，仅在独立运行本文件时使用
INPUT_PDF = "input/健康档案.pdf"
CHROMADB_DIRECTORY = "chromaDB"
CHROMADB_COLLECTION_NAME = "demo001"
DOCS_META_PATH = "documents_meta.json"


def get_embeddings(texts):
    config = EMBEDDING_CONFIGS.get(llmType)
    if not config:
        logger.error(f"不支持的 LLM 类型: {llmType}")
        return []
    try:
        client = OpenAI(base_url=config["base_url"], api_key=config["api_key"])
        data = client.embeddings.create(input=texts, model=config["model"]).data
        return [x.embedding for x in data]
    except Exception as e:
        logger.error(f"生成向量时出错: {e}")
        return []


def generate_vectors(data, max_batch_size=25):
    results = []
    for i in range(0, len(data), max_batch_size):
        batch = data[i:i + max_batch_size]
        response = get_embeddings(batch)
        results.extend(response)
    return results


# ========== 文档元数据管理 ==========

def load_docs_meta(meta_path: str = DOCS_META_PATH) -> List[Dict]:
    """加载文档元数据列表。"""
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_docs_meta(meta_list: List[Dict], meta_path: str = DOCS_META_PATH):
    """保存文档元数据列表。"""
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta_list, f, ensure_ascii=False, indent=2)


def add_doc_meta(filename: str, chunk_count: int, bm25_start: int, bm25_end: int,
                 meta_path: str = DOCS_META_PATH) -> str:
    """添加一条文档元记录，返回 doc_id。"""
    doc_id = uuid.uuid4().hex[:12]
    meta_list = load_docs_meta(meta_path)
    meta_list.append({
        "doc_id": doc_id,
        "filename": filename,
        "chunk_count": chunk_count,
        "bm25_range": [bm25_start, bm25_end],
        "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    save_docs_meta(meta_list, meta_path)
    return doc_id


def remove_doc_meta(doc_id: str, meta_path: str = DOCS_META_PATH) -> Optional[Dict]:
    """删除指定 doc_id 的元数据，返回被删除的记录（未找到返回 None）。"""
    meta_list = load_docs_meta(meta_path)
    removed = None
    new_list = []
    for item in meta_list:
        if item["doc_id"] == doc_id:
            removed = item
        else:
            new_list.append(item)
    if removed:
        save_docs_meta(new_list, meta_path)
    return removed


# ========== 向量数据库 ==========

class MyVectorDBConnector:
    def __init__(self, collection_name, embedding_fn, chromadb_directory="chromaDB"):
        chroma_client = chromadb.PersistentClient(path=chromadb_directory)
        self.collection = chroma_client.get_or_create_collection(name=collection_name)
        self.embedding_fn = embedding_fn

    def reset_collection(self):
        """清空集合并重建（用于清理旧数据）。"""
        chroma_client = self.collection._client
        chroma_client.delete_collection(self.collection.name)
        self.collection = chroma_client.get_or_create_collection(name=self.collection.name)

    def add_documents(self, documents: List[str], doc_id: str = "", filename: str = "") -> List[str]:
        ids = [f"{doc_id}_{i}" for i in range(len(documents))] if doc_id else [uuid.uuid4().hex for _ in range(len(documents))]
        metadatas = [{"doc_id": doc_id, "index": i, "filename": filename} for i in range(len(documents))] if doc_id else None
        self.collection.add(
            embeddings=self.embedding_fn(documents),
            documents=documents,
            ids=ids,
            metadatas=metadatas,
        )
        return documents

    def delete_by_doc_id(self, doc_id: str):
        """删除指定 doc_id 的所有向量。"""
        self.collection.delete(where={"doc_id": doc_id})

    def search(self, query, top_n):
        try:
            results = self.collection.query(
                query_embeddings=self.embedding_fn([query]),
                n_results=top_n,
            )
            return results
        except Exception as e:
            logger.error(f"检索向量数据库时出错: {e}")
            return []


# ========== BM25 语料库 ==========

def save_bm25_corpus(new_documents: List[str], save_path: str = "bm25_db") -> tuple:
    """追加新文档到 BM25 语料库，返回 (起始索引, 结束索引)。"""
    existing = []
    try:
        with open(save_path, 'r', encoding='utf-8') as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    start_idx = len(existing)
    combined = existing + new_documents
    end_idx = len(combined)

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(combined, f, ensure_ascii=False)
    logger.info(f"BM25 语料库更新: {len(existing)} 已有 + {len(new_documents)} 新增 = {len(combined)} 总计")
    return start_idx, end_idx


def rebuild_bm25_without_doc(doc_meta: Dict, save_path: str = "bm25_db"):
    """从 BM25 语料库中移除指定文档的片段，重建语料库。"""
    corpus = []
    try:
        with open(save_path, 'r', encoding='utf-8') as f:
            corpus = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return

    start, end = doc_meta["bm25_range"]
    new_corpus = corpus[:start] + corpus[end:]

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(new_corpus, f, ensure_ascii=False)

    # 更新其余文档的 bm25_range 偏移
    removed_count = end - start
    meta_list = load_docs_meta()
    for item in meta_list:
        if item["bm25_range"][0] >= end:
            item["bm25_range"][0] -= removed_count
            item["bm25_range"][1] -= removed_count
    save_docs_meta(meta_list)

    logger.info(f"BM25 语料库重建完成，移除 {removed_count} 条，剩余 {len(new_corpus)} 条")


# ========== 独立运行入口 ==========

def vectorStoreSave():
    """独立运行时的入口：加载 PDF、拆分、入库。"""
    logger.info(f"开始处理 PDF: {INPUT_PDF}")

    chunks = split_pdf_with_headings(INPUT_PDF)
    if not chunks:
        logger.warning("未提取到有效文本")
        return

    vector_db = MyVectorDBConnector(CHROMADB_COLLECTION_NAME, generate_vectors, CHROMADB_DIRECTORY)
    doc_id = uuid.uuid4().hex[:12]
    vector_db.add_documents(chunks, doc_id=doc_id, filename=os.path.basename(INPUT_PDF))
    logger.info(f"向量入库完成，共 {len(chunks)} 个片段")

    bm25_start, bm25_end = save_bm25_corpus(chunks, "bm25_db")
    add_doc_meta(INPUT_PDF, len(chunks), bm25_start, bm25_end)

    search_results = vector_db.search("张三九的基本信息是什么", 5)
    logger.info(f"测试检索结果数量: {len(search_results['documents'][0])}")


if __name__ == "__main__":
    vectorStoreSave()
