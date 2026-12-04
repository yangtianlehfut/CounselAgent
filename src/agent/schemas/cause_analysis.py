"""案由识别：结构化输出 schema 构建。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, create_model


OTHER_CAUSE_OF_ACTION = "其他"


def build_cause_analysis_schema(crime_names: Sequence[str]) -> type[BaseModel]:
    """Build the decision schema, constraining cause names via Literal."""
    allowed_cause = Literal[(*crime_names, OTHER_CAUSE_OF_ACTION)]
    return create_model(
        "CauseAnalysisDecision",
        cause_name=(
            allowed_cause,
            Field(description="当前支持的案由名称；都不匹配时填“其他”"),
        ),
        most_likely_cause=(
            str,
            Field(
                default="",
                description="未命中支持范围时，你认为本案最可能的规范案由名称；命中时留空",
            ),
        ),
        reason=(str, Field(description="认定依据或未命中原因，不超过40字")),
    )
