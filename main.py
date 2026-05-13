import os
import re
import json
import asyncio
import tempfile
import shutil
import traceback
from contextlib import asynccontextmanager
from typing import List, Tuple, Optional
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn
import logging
from concurrent_log_handler import ConcurrentRotatingFileHandler
import sys
import time
import uuid
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from ragAgent import (
    ToolConfig,
    create_graph,
    save_graph_visualization,
    get_llm,
    get_tools,
    create_chain,
    Config,
    ConnectionPool,
    ConnectionPoolError,
    monitor_connection_pool,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.handlers = []
handler = ConcurrentRotatingFileHandler(
    Config.LOG_FILE,
    maxBytes=Config.MAX_BYTES,
    backupCount=Config.BACKUP_COUNT,
)
handler.setLevel(logging.DEBUG)
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
logger.addHandler(handler)


# ========== Pydantic Models (兼容 OpenAI 格式) ==========

class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    messages: List[Message]
    stream: Optional[bool] = False
    userId: Optional[str] = None
    conversationId: Optional[str] = None


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    choices: List[ChatCompletionResponseChoice]
    system_fingerprint: Optional[str] = None


def format_response(response: str) -> str:
    """格式化响应文本：分段、处理代码块。"""
    paragraphs = re.split(r'\n{2,}', response)
    formatted_paragraphs = []
    for para in paragraphs:
        if '```' in para:
            parts = para.split('```')
            for i, part in enumerate(parts):
                if i % 2 == 1:
                    parts[i] = f"\n```\n{part.strip()}\n```\n"
            para = ''.join(parts)
        else:
            para = para.replace('. ', '.\n')
        formatted_paragraphs.append(para.strip())
    return '\n\n'.join(formatted_paragraphs)


# ========== FastAPI 生命周期 ==========

@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph, tool_config, hybrid_retriever, llm_chat_global, llm_embedding_global, vectorstore
    db_connection_pool = None
    try:
        llm_chat, llm_embedding = get_llm(Config.LLM_TYPE)
        llm_chat_global = llm_chat
        llm_embedding_global = llm_embedding
        tools, hybrid_retriever, vectorstore = get_tools(llm_embedding)
        tool_config = ToolConfig(tools)

        connection_kwargs = {"autocommit": True, "prepare_threshold": 0, "connect_timeout": 5}
        db_connection_pool = ConnectionPool(
            conninfo=Config.DB_URI,
            max_size=20,
            min_size=2,
            kwargs=connection_kwargs,
            timeout=10,
        )

        try:
            db_connection_pool.open()
            logger.info("Database connection pool initialized")
        except Exception as e:
            logger.error(f"Failed to open connection pool: {e}")
            raise ConnectionPoolError(f"无法打开数据库连接池: {str(e)}")

        monitor_connection_pool(db_connection_pool, interval=60)

        try:
            graph = create_graph(db_connection_pool, llm_chat, llm_embedding, tool_config)
        except ConnectionPoolError as e:
            logger.error(f"Graph creation failed: {e}")
            sys.exit(1)

        save_graph_visualization(graph)

    except ConnectionPoolError as e:
        logger.error(f"Connection pool error: {e}")
        sys.exit(1)
    except Exception as e:
        # 画图等非核心功能失败不应阻断服务
        logger.warning(f"Non-critical error during startup, continuing: {e}")

    yield

    if db_connection_pool and not db_connection_pool.closed:
        db_connection_pool.close()
        logger.info("Database connection pool closed")
    logger.info("The service has been shut down")


app = FastAPI(lifespan=lifespan)


# ========== 请求处理 ==========

async def handle_non_stream_response(user_input, graph, tool_config, config) -> JSONResponse:
    content = None
    try:
        events = graph.stream({"messages": [{"role": "user", "content": user_input}], "rewrite_count": 0}, config)
        for event in events:
            for value in event.values():
                if "messages" not in value or not isinstance(value["messages"], list):
                    logger.warning("No valid messages in response")
                    continue

                last_message = value["messages"][-1]

                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    for tool_call in last_message.tool_calls:
                        if isinstance(tool_call, dict) and "name" in tool_call:
                            logger.info(f"Calling tool: {tool_call['name']}")
                    continue

                if hasattr(last_message, "content"):
                    content = last_message.content
                    if hasattr(last_message, "name") and last_message.name in tool_config.get_tool_names():
                        logger.info(f"Tool Output [{last_message.name}]: {content}")
                    else:
                        logger.info(f"Final Response is: {content}")
                else:
                    logger.info("Message has no content, skipping")
    except ValueError as ve:
        logger.error(f"Value error in response processing: {ve}")
    except Exception as e:
        logger.error(f"Error processing response: {e}")

    formatted_response = str(format_response(content)) if content else "No response generated"
    logger.info(f"Results for Formatting: {formatted_response}")

    try:
        response = ChatCompletionResponse(
            choices=[ChatCompletionResponseChoice(
                index=0,
                message=Message(role="assistant", content=formatted_response),
                finish_reason="stop",
            )]
        )
    except Exception as resp_error:
        logger.error(f"Error creating response object: {resp_error}")
        response = ChatCompletionResponse(
            choices=[ChatCompletionResponseChoice(
                index=0,
                message=Message(role="assistant", content="Error generating response"),
                finish_reason="error",
            )]
        )

    logger.info(f"Send response content: \n{response}")
    return JSONResponse(content=response.model_dump())


async def handle_stream_response(user_input, graph, config) -> StreamingResponse:
    def run_graph():
        """同步运行图，返回最终状态的所有消息。"""
        all_messages = []
        for event in graph.stream(
            {"messages": [{"role": "user", "content": user_input}], "rewrite_count": 0}, config
        ):
            for value in event.values():
                msgs = value.get("messages", [])
                if isinstance(msgs, list):
                    all_messages.extend(msgs)
                elif msgs:
                    all_messages.append(msgs)
        return all_messages

    async def generate_stream():
        try:
            chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
            loop = asyncio.get_event_loop()
            messages = await loop.run_in_executor(None, run_graph)

            # 从图执行结果中提取上下文（工具输出）和最终问题
            context = ""
            question = user_input
            for msg in reversed(messages):
                if hasattr(msg, "name") and msg.name and hasattr(msg, "content"):
                    context = msg.content
                    break
            for msg in reversed(messages):
                if msg.__class__.__name__ == "HumanMessage" and hasattr(msg, "content"):
                    question = msg.content
                    break

            if not context:
                context = "无特定上下文，请基于通用知识直接回答用户问题。"

            # 用 generate 链流式调用 LLM，逐 token 输出
            generate_chain = create_chain(llm_chat_global, Config.PROMPT_TEMPLATE_TXT_GENERATE)
            for chunk in generate_chain.stream({"context": context, "question": question}):
                content = getattr(chunk, "content", "")
                if content:
                    # 将大 chunk 拆成单字符逐个发送，实现逐字输出效果
                    for char in content:
                        yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'choices': [{'index': 0, 'delta': {'content': char}, 'finish_reason': None}]})}\n\n"
                        await asyncio.sleep(0.02)

            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
        except Exception as e:
            logger.error(f"Stream error: {repr(e)}\n{traceback.format_exc()}")
            yield f"data: {json.dumps({'error': 'Stream processing failed'})}\n\n"

    return StreamingResponse(generate_stream(), media_type="text/event-stream")


# ========== API 路由 ==========

async def get_dependencies() -> Tuple:
    if not graph or not tool_config:
        raise HTTPException(status_code=500, detail="Service not initialized")
    return graph, tool_config


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, dependencies: Tuple = Depends(get_dependencies)):
    try:
        graph, tool_config = dependencies
        if not request.messages or not request.messages[-1].content:
            logger.error("Invalid request: Empty or invalid messages")
            raise HTTPException(status_code=400, detail="Messages cannot be empty or invalid")

        user_input = request.messages[-1].content
        logger.info(f"The user's user_input is: {user_input}")

        config = {
            "configurable": {
                "thread_id": f"{getattr(request, 'userId', 'unknown')}@@{getattr(request, 'conversationId', 'default')}",
                "user_id": getattr(request, 'userId', 'unknown'),
            }
        }

        if request.stream:
            return await handle_stream_response(user_input, graph, config)
        return await handle_non_stream_response(user_input, graph, tool_config, config)

    except Exception as e:
        logger.error(f"Error handling chat completion:\n\n {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """上传 PDF/TXT 文档到知识库。"""
    filename = file.filename.lower()
    if not (filename.endswith('.pdf') or filename.endswith('.txt')):
        raise HTTPException(400, "仅支持 PDF 和 TXT 文件")

    suffix = '.pdf' if filename.endswith('.pdf') else '.txt'
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        from utils.document_processor import split_pdf_with_headings, split_txt_plain

        if suffix == '.pdf':
            chunks = split_pdf_with_headings(tmp_path)
        else:
            chunks = split_txt_plain(tmp_path)

        if not chunks:
            raise HTTPException(422, "未能从文件中提取到有效文本")

        from vectorSave import MyVectorDBConnector, generate_vectors, save_bm25_corpus, add_doc_meta

        # 生成 doc_id，存入向量数据库（带元数据）
        import uuid as _uuid
        doc_id = _uuid.uuid4().hex[:12]
        vector_db = MyVectorDBConnector(Config.CHROMADB_COLLECTION_NAME, generate_vectors, Config.CHROMADB_DIRECTORY)
        vector_db.add_documents(chunks, doc_id=doc_id, filename=file.filename)

        # 更新 BM25 语料库并记录元数据
        bm25_start, bm25_end = save_bm25_corpus(chunks, Config.BM25_PERSIST_PATH)
        add_doc_meta(file.filename, len(chunks), bm25_start, bm25_end)

        # 重载 BM25 索引
        hybrid_retriever.reload_bm25()

        logger.info(f"文档上传成功: {file.filename}, {len(chunks)} 个片段, doc_id={doc_id}")
        return {"status": "success", "filename": file.filename, "chunks": len(chunks), "doc_id": doc_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文档上传失败: {e}")
        raise HTTPException(500, f"处理失败: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/v1/documents/list")
async def list_documents():
    """返回已入库的文档列表。"""
    from vectorSave import load_docs_meta
    meta_list = load_docs_meta()
    return {"documents": meta_list}


@app.delete("/v1/documents/{doc_id}")
async def delete_document(doc_id: str):
    """删除指定文档：从 ChromaDB、BM25 语料库和元数据中移除。"""
    from vectorSave import remove_doc_meta, rebuild_bm25_without_doc, MyVectorDBConnector, generate_vectors

    logger.info(f"收到删除请求: doc_id={doc_id}")

    removed = remove_doc_meta(doc_id)
    if not removed:
        logger.warning(f"文档不存在: doc_id={doc_id}")
        raise HTTPException(404, f"文档 {doc_id} 不存在")

    try:
        # 从 ChromaDB 删除
        vector_db = MyVectorDBConnector(Config.CHROMADB_COLLECTION_NAME, generate_vectors, Config.CHROMADB_DIRECTORY)
        vector_db.delete_by_doc_id(doc_id)
        logger.info(f"ChromaDB 删除完成: doc_id={doc_id}")

        # 重建 BM25 语料库
        rebuild_bm25_without_doc(removed, Config.BM25_PERSIST_PATH)

        # 重载 BM25 索引
        hybrid_retriever.reload_bm25()

        logger.info(f"文档删除成功: {removed['filename']} (doc_id={doc_id})")
        return {"status": "success", "deleted": removed["filename"]}

    except Exception as e:
        logger.error(f"文档删除失败: {e}", exc_info=True)
        raise HTTPException(500, f"删除失败: {str(e)}")


@app.post("/v1/documents/reset")
async def reset_knowledge_base():
    """清空整个知识库（向量库 + BM25 + 元数据），用于清理旧数据。"""
    from vectorSave import MyVectorDBConnector, generate_vectors, save_docs_meta
    from langchain_chroma import Chroma

    try:
        # 清空 ChromaDB 集合
        vector_db = MyVectorDBConnector(Config.CHROMADB_COLLECTION_NAME, generate_vectors, Config.CHROMADB_DIRECTORY)
        vector_db.reset_collection()

        # 重新初始化 LangChain Chroma 包装器（原集合已被删除）
        vectorstore = Chroma(
            persist_directory=Config.CHROMADB_DIRECTORY,
            collection_name=Config.CHROMADB_COLLECTION_NAME,
            embedding_function=llm_embedding_global,
        )
        hybrid_retriever.update_vectorstore(vectorstore)

        # 清空 BM25 语料库
        with open(Config.BM25_PERSIST_PATH, 'w', encoding='utf-8') as f:
            import json as _json
            _json.dump([], f)

        # 清空文档元数据
        save_docs_meta([])

        # 重载 BM25 索引
        hybrid_retriever.reload_bm25()

        logger.info("知识库已重置")
        return {"status": "success", "message": "知识库已清空，请重新上传文档"}
    except Exception as e:
        logger.error(f"重置失败: {e}", exc_info=True)
        raise HTTPException(500, f"重置失败: {str(e)}")


if __name__ == "__main__":
    logger.info(f"Start the server on port {Config.PORT}")
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
