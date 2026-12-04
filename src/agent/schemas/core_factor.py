"""核心要素追问：结构化输出 schema 构建。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, create_model


def build_core_factor_schema(keywords: Sequence[str]) -> type[BaseModel]:
    """Build the extraction schema, constraining factor names via Literal."""
    allowed_keyword = Literal[(*keywords,)]
    factor_answer = create_model(
        "CoreFactorAnswer",
        keyword=(
            allowed_keyword,
            Field(description="要素名称"),
        ),
        answer=(
            str,
            Field(description="对该要素问题的回答，允许只包含部分线索"),
        ),
        complete=(
            bool,
            Field(description="该要素是否已问清；只拿到部分线索时为 False"),
        ),
        reason=(
            str,
            Field(description="这样填写的原因：依据用户的哪句话、为何判定为部分线索或完整"),
        ),
    )
    return create_model(
        "CoreFactorExtraction",
        factors=(
            list[factor_answer],
            Field(
                default_factory=list,
                description="只列出用户已回答的要素，无答案的要素不要出现",
            ),
        ),
    )
