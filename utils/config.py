import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """统一的配置类，集中管理所有常量"""
    # prompt文件路径
    PROMPT_TEMPLATE_TXT_AGENT = "prompts/prompt_template_agent.txt"
    PROMPT_TEMPLATE_TXT_GRADE = "prompts/prompt_template_grade.txt"
    PROMPT_TEMPLATE_TXT_REWRITE = "prompts/prompt_template_rewrite.txt"
    PROMPT_TEMPLATE_TXT_GENERATE = "prompts/prompt_template_generate.txt"

    # Chroma 数据库配置
    CHROMADB_DIRECTORY = "chromaDB"
    CHROMADB_COLLECTION_NAME = "demo001"

    # BM25 持久化路径
    BM25_PERSIST_PATH = "bm25_db"

    # 文档元数据路径
    DOCS_META_PATH = "documents_meta.json"

    # 日志持久化存储
    LOG_FILE = "output/app.log"
    MAX_BYTES = 5 * 1024 * 1024  # 修复了原代码的逗号语法错误
    BACKUP_COUNT = 3

    # 数据库 URI
    DB_URI = os.getenv("DB_URI", "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable")

    # LLM 类型
    LLM_TYPE = "qwen"

    # API服务地址和端口
    HOST = "0.0.0.0"
    PORT = 8012

    # ================= RAG 升级配置 =================
    # 混合检索 Top-K 配置
    VECTOR_TOP_K = 5
    BM25_TOP_K = 5

    # 重排模型配置 (使用兼容OpenAI格式的重排API，例如硅基流动或本地BGE)
    RERANK_API_BASE = os.getenv("RERANK_API_BASE", "https://api.siliconflow.cn/v1")
    RERANK_API_KEY = os.getenv("RERANK_API_KEY", "")
    RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
    RERANK_TOP_N = 3  # 重排后保留的文档数量

    # 联网搜索工具配置 (Tavily 为例)
    SEARCH_API_KEY = os.getenv("SEARCH_API_KEY", "")