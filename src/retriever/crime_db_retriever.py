from functools import lru_cache
from typing import Dict, List

from src.config import config
from src.retriever.base_db_retriever import BaseDBRetriever


class CrimeNotFoundError(LookupError):
    def __init__(self, crime_name: str):
        self.crime_name = crime_name
        super().__init__(f"罪名不存在：{crime_name}")


class CrimeDBRetriever(BaseDBRetriever):
    def get_db_path(self) -> str:
        return config.CRIME_DB_PATH

    @lru_cache(maxsize=1)
    def get_all_crime(self) -> List[Dict[str, str]]:
        sql = """
        SELECT name, article, constitution, non_constitution
        FROM crime
        ORDER BY id
        """
        return super()._query(sql)

    @lru_cache(maxsize=1)
    def get_all_crime_name(self):
        return [entry["name"] for entry in self.get_all_crime()]

    @lru_cache(maxsize=10)
    def get_core_factors(self, crime_name: str) -> List[Dict[str, str]]:
        sql = """
        SELECT q.keyword, q.question
        FROM crime AS c
        LEFT JOIN crime_question AS q ON q.crime_id = c.id
        WHERE c.name = ?
        ORDER BY q.id
        """
        rows = super()._query(sql, (crime_name,))
        if not rows:
            raise CrimeNotFoundError(crime_name)

        return [
            {"keyword": row["keyword"], "question": row["question"]}
            for row in rows
            if row["keyword"] is not None
        ]

    @lru_cache(maxsize=10)
    def get_tags(self, crime_name: str) -> List[str]:
        sql = """
        SELECT t.tag_name
        FROM crime AS c
        LEFT JOIN crime_fact_tag AS t ON t.crime_id = c.id
        WHERE c.name = ?
        ORDER BY t.id
        """
        rows = super()._query(sql, (crime_name,))
        if not rows:
            raise CrimeNotFoundError(crime_name)

        return [row["tag_name"] for row in rows if row["tag_name"] is not None]
        

crime_db_retriever = CrimeDBRetriever()
