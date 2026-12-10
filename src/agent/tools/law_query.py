"""LangChain tools backed by the law database retriever."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.retriever.law_db_retriever import law_db_retriever
from src.retriever.law_name_level_db_retriever import law_name_level_db_retriever


class ArticleQuery(BaseModel):
    """An exact law and article-number lookup."""

    law_name: str = Field(
        description=(
            "法律正式完整名称，不得使用简称、俗称或自行补改的版本名称，不需要带《》。例如使用"
            "“中华人民共和国刑法”而不是“刑法”，使用"
            "“中华人民共和国刑法修正案（十二）”而不是"
            "“中华人民共和国刑法修正案十二”。"
        )
    )
    article_no: str = Field(
        description=(
            "数据库中登记的原始中文条文编号，必须保留原格式，不要转换成"
            "阿拉伯数字。支持以下四种格式："
            "A 标准法条，例如“第一百零一条”；"
            "B 之 X 附加条文，例如“第一百二十条之二”；"
            "C 自定义条目系列，例如“条目五十一”；"
            "D 全文标记，使用“全文”。"
        )
    )


class GetArticlesInput(BaseModel):
    """Input schema for a batch of exact article lookups."""

    queries: list[ArticleQuery] = Field(
        min_length=1,
        description="需要查询的法律名称和条文编号，可一次传入多条。",
    )


@tool("get_articles", args_schema=GetArticlesInput)
def get_articles(queries: list[ArticleQuery]) -> list[dict[str, Any]]:
    """按准确的法律名称和中文条文编号批量查询法条原文及其章节信息。

    每条查询返回一条结果，带 status 字段：命中时 status="success" 并附法条原文，
    未命中时 status="error" 并附 error 错误信息。

    支持的法律名称覆盖：
    1. 宪法及宪法相关法、民法商法、行政法、经济法、社会法、刑法，以及
       诉讼与非诉讼程序法等主要法律部门中的中华人民共和国法律；
    2. 中华人民共和国宪法修正案和中华人民共和国刑法修正案；
    3. 全国人民代表大会常务委员会作出的法律解释；
    4. 全国人民代表大会常务委员会关于修改法律、批准、授权及法律问题的
       决定和决议，以及军事、特别行政区等相关法律文件。

    法律名称必须使用完整名称，例如“中华人民共和国刑法”“中华人民共和国
    民法典”“中华人民共和国刑法修正案（十二）”。。
    """
    article_queries = [
        (query.law_name, query.article_no)
        for query in queries
    ]
    return law_db_retriever.get_articles(article_queries)


class SearchLawsInput(BaseModel):
    """Input schema for regex-based law-name search."""

    keywords: list[str] = Field(
        min_length=1,
        description=(
            "一个或多个正则关键词，每个关键词独立匹配，互不影响。"
            "关键词可以是简称，不要带《》。例如 [\"刑法\",\"民法典\"] 会分别返回"
            "含“刑法”的法律名称和含“民法典”的法律名称。"
        ),
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="每个关键词最多返回的条数，默认 5，结果按常用程度排序。",
    )


@tool("search_laws", args_schema=SearchLawsInput)
def search_laws(keywords: list[str], limit: int = 5) -> list[list[str]]:
    """按关键词（可多个）搜索法律全称，结果按常用程度排序。

    用于确认法律的准确全称：遇到法律名称错误时，调用本工具查询正确的法律名称。返回 list[list[str]]，与传入的 keywords 顺序一一对应，每个子列表是该
    关键词命中的法律（越常用越靠前）；某个关键词没命中时对应空列表。
    """
    return law_name_level_db_retriever.search_laws(keywords, limit=limit)


LAW_QUERY_TOOLS = (get_articles, search_laws)
