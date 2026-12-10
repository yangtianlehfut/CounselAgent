import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

from src.config import config
from src.logger import get_logger
from src.retriever.base_db_retriever import BaseDBRetriever

logger = get_logger(__name__)


class LawNameLevelDBRetriever(BaseDBRetriever):
    def get_db_path(self) -> str:
        return config.LAW_NAMES_LEVEL_DB_PATH

    @lru_cache(maxsize=1)
    def get_all_laws_with_level(self) -> List[Dict[str, Any]]:
        sql = """
        SELECT law_name, level
        FROM law_name_level
        ORDER BY level ASC, law_name ASC
        """
        rows = super()._query(sql)
        return [{"law_name": row["law_name"], "level": int(row["level"])} for row in rows]

    @lru_cache(maxsize=1)
    def get_all_law_names(self) -> List[str]:
        return [item["law_name"] for item in self.get_all_laws_with_level()]

    def search_laws(self, keywords: Sequence[str], limit: int = 20) -> List[List[str]]:
        """每个关键词独立做正则匹配，关键词之间互不影响（OR）。

        返回 list[list[str]]，与传入的 keywords 顺序一一对应，每个子列表是该关键词
        命中的法律全称（按 level 升序）。limit 对每个关键词各自生效，limit <= 0 表示不限量。
        """
        law_names = self.get_all_law_names()

        results: List[List[str]] = []
        for keyword in keywords or []:
            pattern = self._compile_pattern(keyword)
            if pattern is None:
                results.append([])
                continue

            matched = [name for name in law_names if pattern.search(name)]
            results.append(matched if limit <= 0 else matched[:limit])
        return results

    @staticmethod
    def _compile_pattern(keyword: str) -> Optional[Any]:
        """编译单个关键词，空值或非法正则返回 None 并记录日志。"""
        text = (keyword or "").strip()
        if not text:
            return None
        try:
            return re.compile(text, re.IGNORECASE)
        except re.error as exc:
            logger.warning(f"正则编译失败，已跳过关键词 {text}：{exc}")
            return None


law_name_level_db_retriever = LawNameLevelDBRetriever()