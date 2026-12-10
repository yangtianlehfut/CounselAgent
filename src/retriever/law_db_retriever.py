from functools import lru_cache
from typing import List, Dict, Any, Tuple

from src.logger import get_logger
from src.retriever.base_db_retriever import BaseDBRetriever
from src.config import config

logger = get_logger(__name__)

class LawDBRetriever(BaseDBRetriever):
    def get_db_path(self) -> str:
        return config.LAW_DB_PATH

    @lru_cache(maxsize=1)
    def _get_all_laws(self) -> List[str]:
        sql = """
        SELECT DISTINCT law_name FROM articles WHERE status IN ('现行有效','已被修改')
        """
        rows = super()._query(sql)
        return [r["law_name"] for r in rows]

    def get_articles(self, article_queries: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        if not article_queries:
            return []
        conditions = " OR ".join(["(law_name = ? AND article_no = ?)"] * len(article_queries))
        params = []
        for law_id, art_no in article_queries:
            params.append(law_id)
            params.append(art_no)

        sql = f"""
        SELECT law_name, article_no, article_text
        FROM articles
        WHERE {conditions}
        """
        rows = super()._query(sql, tuple(params))
        mapping = {(r["law_name"], r["article_no"]): r for r in rows}

        results: List[Dict[str, Any]] = []
        law_names = set(self._get_all_laws())
        for law_name, article_no in article_queries:
            row = mapping.get((law_name, article_no))
            if row is not None:
                results.append({"status": "success", "article_text": row["article_text"]})
            else:
                error = (
                    f"法律名称错误：{law_name}"
                    if law_name not in law_names
                    else f"未找到《{law_name}》{article_no}"
                )
                results.append({
                    "status": "error",
                    "error": error,
                })
        return results

law_db_retriever = LawDBRetriever()
