import json
import logging
import requests
from datetime import datetime
from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma
from langchain_core.tools.retriever import create_retriever_tool
from langchain_core.tools import tool
from utils.config import Config
import jieba


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============ 1. 混合检索工具 (Vector + BM25) ============
class HybridRetrieverTool:
    def __init__(self, vectorstore, bm25_corpus_path):
        self.vectorstore = vectorstore
        self.bm25_corpus_path = bm25_corpus_path
        self._load_bm25()

    def _load_bm25(self):
        """从磁盘加载 BM25 语料库。"""
        try:
            with open(self.bm25_corpus_path, 'r', encoding='utf-8') as f:
                self.corpus = json.load(f)
            if self.corpus:
                self.bm25 = BM25Okapi([list(jieba.cut(doc)) for doc in self.corpus])
                logger.info(f"BM25 加载完成，共 {len(self.corpus)} 条语料")
            else:
                self.bm25 = None
                logger.info("BM25 语料库为空，将退化为纯向量检索。")
        except FileNotFoundError:
            logger.warning("未找到 BM25 语料库，将退化为纯向量检索。")
            self.bm25 = None
            self.corpus = []

    def reload_bm25(self):
        """重新加载 BM25 索引（上传新文档后调用）。"""
        self._load_bm25()

    def update_vectorstore(self, vectorstore):
        """更新向量数据库引用（重置后调用）。"""
        self.vectorstore = vectorstore

    def _get_bm25_filename(self, idx: int) -> str:
        """根据 BM25 语料索引查找对应的文件名。"""
        try:
            with open(Config.DOCS_META_PATH, 'r', encoding='utf-8') as f:
                meta_list = json.load(f)
            for doc in meta_list:
                start, end = doc["bm25_range"]
                if start <= idx < end:
                    return doc["filename"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass
        return "未知文档"

    def search(self, query: str) -> str:
        results = {}  # key=文本, value=来源前缀

        # 1. 向量检索（从 Document.metadata 中获取 filename）
        vector_docs = self.vectorstore.similarity_search(query, k=Config.VECTOR_TOP_K)
        for doc in vector_docs:
            filename = doc.metadata.get("filename", "未知文档") if doc.metadata else "未知文档"
            logger.info(f"向量检索结果: filename={filename}, metadata={doc.metadata}")
            key = doc.page_content
            if key not in results:
                results[key] = filename

        # 2. BM25 检索（通过 bm25_range 定位 filename）
        if self.bm25:
            tokenized_query = list(jieba.cut(query))
            bm25_scores = self.bm25.get_scores(tokenized_query)
            top_n_indices = bm25_scores.argsort()[-Config.BM25_TOP_K:][::-1]
            for idx in top_n_indices:
                if bm25_scores[idx] > 0:
                    key = self.corpus[idx]
                    if key not in results:
                        results[key] = self._get_bm25_filename(idx)

        if not results:
            return "未找到相关文档。"

        # 拼接结果，每段前加来源标注
        return "\n\n".join(f"[来源: {src}]\n{text}" for text, src in results.items())


# ============ 2. 联网搜索工具 ============
@tool
def web_search(query: str) -> str:
    """当知识库中没有相关信息，或者需要查询最新的实时信息、新闻、天气时使用此工具。"""
    try:
        # 使用 Tavily API 作为示例 (需安装 requests)
        url = "https://api.tavily.com/search"
        payload = {"api_key": Config.SEARCH_API_KEY, "query": query, "max_results": 3}
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            return "\n\n".join([r.get("content", "") for r in results])
        return "搜索服务暂时不可用。"
    except Exception as e:
        logger.error(f"搜索出错: {e}")
        return "搜索执行失败。"


# ============ 3. 时间感知工具 ============
@tool
def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """获取当前的日期和时间。当用户询问'今天几号'、'现在几点'时使用。"""
    return datetime.now().strftime(format)


# ============ 工具装配工厂 ============
def get_tools(llm_embedding):
    vectorstore = Chroma(
        persist_directory=Config.CHROMADB_DIRECTORY,
        collection_name=Config.CHROMADB_COLLECTION_NAME,
        embedding_function=llm_embedding,
    )

    # 实例化混合检索器
    hybrid_retriever = HybridRetrieverTool(vectorstore, Config.BM25_PERSIST_PATH)

    # 将混合检索包装为 Langchain Tool 格式
    @tool
    def hybrid_retrieve(query: str) -> str:
        """这是健康档案查询工具，结合了向量搜索和关键词搜索，搜索并返回用户的健康档案信息。"""
        return hybrid_retriever.search(query)

    return [hybrid_retrieve, web_search, get_current_time], hybrid_retriever, vectorstore