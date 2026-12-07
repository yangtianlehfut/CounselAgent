"""核心要素追问：结构化输出 schema 构建。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, create_model


# 核心要素的收集状态：
# - missing：完全缺失
# - partial：只收集到部分线索
# - complete：已问清
# - deferred：缺失的信息要等将来才能知道，当前无法收集完整
FactorStatus = Literal["missing", "partial", "complete", "deferred"]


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
        status=(
            FactorStatus,
            Field(
                description=(
                    "complete：该要素已问清，或用户已明确表示记不清、忘记、不愿说；"
                    "partial：缺失部分用户本人能够回答，继续追问可获得新信息；"
                    "deferred：缺失部分由外部主体提供，用户本人当前无法知道，继续追问用户也拿不到新信息；"
                    "missing：完全缺失（完全没有信息的事项不输出即可，默认就是 missing）。"
                    "二者不得混用：继续追问用户可能得到答案的，不得标 deferred；追问也拿不到的，不得标 partial。"
                )
            ),
        ),
        reason=(
            str,
            Field(
                description="这样填写的原因：依据用户的哪句话、为何判定为部分线索或完整、还有哪些内容待确认",
                max_length=50,
            ),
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
