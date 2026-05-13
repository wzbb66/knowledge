import re
import logging
from typing import List, Optional
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# 匹配常见中英文标题格式：Markdown #/##、中文"第X章"、数字编号 "1." / "1.1"
_HEADING_RE = re.compile(
    r'^(?:'
    r'#{1,2}\s+'
    r'|(?:第[一二三四五六七八九十百千\d]+[章节部分篇][\s：:]*\S)'
    r'|(?:\d+(?:\.\d+){0,1})\s+\S'
    r')',
    re.MULTILINE,
)

# 中文文档切分优先级分隔符
_CN_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
# 英文文档切分优先级分隔符
_EN_SEPARATORS = ["\n\n", "\n", ".", "!", "?", ";", ",", " ", ""]


def split_by_headings(text: str) -> List[str]:
    """按 H1/H2 标题切分文本，返回各 section 列表。"""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [text] if text.strip() else []

    sections = []
    # 标题前的前言部分
    preamble = text[:matches[0].start()].strip()
    if preamble:
        sections.append(preamble)

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[start:end].strip()
        if section:
            sections.append(section)

    return sections


def merge_small_chunks(chunks: List[str], min_size: int = 100) -> List[str]:
    """合并过小的片段到相邻块，保持语义连贯。"""
    if not chunks:
        return chunks

    merged = [chunks[0]]
    for chunk in chunks[1:]:
        if len(chunk) < min_size:
            # 合并到前一个块
            merged[-1] = merged[-1] + "\n" + chunk
        else:
            merged.append(chunk)

    # 如果合并后第一个块仍然太小，尝试与第二个块合并
    if len(merged) > 1 and len(merged[0]) < min_size:
        merged[1] = merged[0] + "\n" + merged[1]
        merged.pop(0)

    return merged


def split_pdf_with_headings(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    min_chunk_size: int = 100,
    page_numbers: Optional[List[int]] = None,
) -> List[str]:
    """
    PDF 标题感知拆分：
    1. 加载 PDF 拼接全文
    2. 按标题切分 section
    3. 每个 section 用 RecursiveCharacterTextSplitter 细分
    4. 合并过小片段
    """
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    if page_numbers is not None:
        docs = [d for i, d in enumerate(docs) if i in page_numbers]

    full_text = "\n".join(doc.page_content for doc in docs)
    if not full_text.strip():
        logger.warning(f"PDF 文件无有效文本: {file_path}")
        return []

    # 按标题切分
    sections = split_by_headings(full_text)
    logger.info(f"PDF 标题切分得到 {len(sections)} 个 section")

    # 递归切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_CN_SEPARATORS,
    )

    all_chunks = []
    for section in sections:
        docs = text_splitter.create_documents([section])
        all_chunks.extend(doc.page_content for doc in docs)

    logger.info(f"递归切分后共 {len(all_chunks)} 个片段")

    # 合并小片段
    all_chunks = merge_small_chunks(all_chunks, min_chunk_size)
    logger.info(f"合并后最终 {len(all_chunks)} 个片段")

    return all_chunks


def split_txt_plain(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[str]:
    """TXT 简单拆分：加载文件，用 RecursiveCharacterTextSplitter 切分。"""
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()

    full_text = "\n".join(doc.page_content for doc in docs)
    if not full_text.strip():
        logger.warning(f"TXT 文件无有效文本: {file_path}")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_CN_SEPARATORS,
    )

    split_docs = text_splitter.create_documents([full_text])
    chunks = [doc.page_content for doc in split_docs]
    logger.info(f"TXT 切分得到 {len(chunks)} 个片段")
    return chunks
