"""类案检索画像：查询改写与标签选择的结构化输出。"""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
)

from src.config import config


CustomRetrievalTag = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=config.MIN_TAG_LENGTH,
        max_length=config.MAX_TAG_LENGTH,
    ),
]


class CaseRetrievalProfile(BaseModel):
    """用于语义召回和标签召回的结构化检索条件。"""

    rewritten_query: str = Field(
        description=(
            "根据历史聊天和已知案件要素改写的完整案件事实描述，"
            "用于语义检索，不包含法律结论"
        )
    )
    preset_tags: list[str] = Field(
        default_factory=list,
        description="从罪名预设标签中选择的、与本案事实相关的标签",
    )
    custom_tags: list[CustomRetrievalTag] = Field(
        default_factory=list,
        max_length=config.MAX_CUSTOM_TAG_COUNT,
        description=(
            f"预设标签不足时补充的{config.MIN_TAG_LENGTH}至"
            f"{config.MAX_TAG_LENGTH}字自定义标签，最多"
            f"{config.MAX_CUSTOM_TAG_COUNT}个"
        ),
    )
