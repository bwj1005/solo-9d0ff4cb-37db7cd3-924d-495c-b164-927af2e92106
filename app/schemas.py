"""请求 / 响应数据模型（带 /docs 示例）。"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_READINGS = 10_000
MAX_GROUP_WAIT_SECONDS = 300.0


class SegmentIn(BaseModel):
    """一段从 1 开始编号的振动片段。"""

    pump_id: str = Field(..., min_length=1, description="泵号（同一台泵用同一个编号）")
    seq: int = Field(..., ge=1, description="片段序号，从 1 开始，按序递增")
    readings: list[float] = Field(
        ...,
        min_length=1,
        max_length=MAX_READINGS,
        description="该片段的振动读数（振幅序列）",
    )

    @field_validator("readings")
    @classmethod
    def _finite(cls, values: list[float]) -> list[float]:
        for value in values:
            if not math.isfinite(value):
                raise ValueError("readings 必须全部为有限数值")
        return values

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "pump_id": "P-101",
                    "seq": 1,
                    "readings": [0.12, 0.15, 0.11, 0.18, 0.14],
                }
            ]
        }
    }


class BatchIn(BaseModel):
    """一次提交的一批片段，可以来自不同泵（合批）。"""

    segments: list[SegmentIn] = Field(..., min_length=1)
    batch_id: str | None = Field(
        None, description="可选批次号；不传则由服务端生成，用于排查迟到批次"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "batch_id": "batch-20261206-001",
                    "segments": [
                        {"pump_id": "P-101", "seq": 1, "readings": [0.12, 0.15, 0.11]},
                        {"pump_id": "P-102", "seq": 1, "readings": [0.31, 0.28, 0.33]},
                    ],
                }
            ]
        }
    }


class CorrectionIn(BaseModel):
    """对已受理片段的更正。"""

    pump_id: str = Field(..., min_length=1)
    seq: int = Field(..., ge=1, description="被更正的片段序号")
    readings: list[float] = Field(..., min_length=1, max_length=MAX_READINGS)

    @field_validator("readings")
    @classmethod
    def _finite(cls, values: list[float]) -> list[float]:
        for value in values:
            if not math.isfinite(value):
                raise ValueError("readings 必须全部为有限数值")
        return values

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "pump_id": "P-101",
                    "seq": 2,
                    "readings": [0.20, 0.24, 0.22, 0.25],
                }
            ]
        }
    }


class ItemResult(BaseModel):
    pump_id: str
    seq: int
    status: Literal["applied", "buffered", "duplicate", "stale"]
    prediction: float | None = Field(
        None, description="status=applied 时，基于该段产生的下一段振幅预测"
    )
    detail: str


class BatchResponse(BaseModel):
    batch_id: str
    results: list[ItemResult]


class PredictionOut(BaseModel):
    pump_id: str
    base_seq: int = Field(..., description="基于第几段产生，预测的是 base_seq+1 段")
    target_seq: int
    amplitude: float
    model_version: int
    created_at: str


class CorrectionResponse(BaseModel):
    pump_id: str
    seq: int
    status: Literal["corrected", "duplicate"]
    model_version: int
    invalidated_base_seqs: list[int] = Field(
        ..., description="立即停供的旧预测（按其 base_seq 列出）"
    )
    new_predictions: list[PredictionOut]


class MissingResponse(BaseModel):
    pump_id: str
    next_expected_seq: int
    missing_seqs: list[int]
    buffered_seqs: list[int]
    waiting: bool = Field(..., description="是否存在已缓冲、正在等补报的片段")


class PumpStatusOut(BaseModel):
    pump_id: str
    next_expected_seq: int
    applied_count: int
    buffered_count: int
    active_prediction_count: int
    model_version: int
    waiting: bool
    latest_prediction: PredictionOut | None


class GroupQueryIn(BaseModel):
    """同轮多泵预测的对齐查询：所有泵都要有预测到同一目标段，才整组返回。"""

    pump_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=200,
        description="要对照的泵号列表；重复泵号会被去重，返回顺序按首次出现",
    )
    target_seq: int = Field(
        ...,
        ge=2,
        description="预测目标段号；泵须已入模到 target_seq - 1 段才有该段的有效预测",
    )
    max_wait_seconds: float = Field(
        ...,
        ge=0,
        le=MAX_GROUP_WAIT_SECONDS,
        description=(
            "最长等待秒数；0 表示只查一次不等待。期间任一被查泵的该目标段预测"
            "新增/更正/失效都会重新核对，到期仍未齐则只列缺预测的泵"
        ),
    )

    @field_validator("pump_ids")
    @classmethod
    def _non_empty_and_unique(cls, values: list[str]) -> list[str]:
        seen: list[str] = []
        for value in values:
            if not value or not value.strip():
                raise ValueError("pump_ids 不能包含空泵号")
            if value not in seen:
                seen.append(value)
        if not seen:
            raise ValueError("pump_ids 不能为空")
        return seen

    @field_validator("max_wait_seconds")
    @classmethod
    def _finite_wait(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("max_wait_seconds 必须为有限数值")
        return value

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "pump_ids": ["P-101", "P-102"],
                    "target_seq": 2,
                    "max_wait_seconds": 10,
                }
            ]
        }
    }


class GroupPredictionItem(BaseModel):
    pump_id: str
    prediction: PredictionOut


class GroupQueryOut(BaseModel):
    target_seq: int
    complete: bool = Field(
        ..., description="True=全部泵齐备，整组返回；False=到期仍有缺预测"
    )
    waited_seconds: float = Field(..., description="实际等待时长")
    predictions: list[GroupPredictionItem] = Field(
        ..., description="complete=True 时每个泵一条；complete=False 时为空"
    )
    missing_pump_ids: list[str] = Field(
        ..., description="complete=False 时，列出该目标段没有有效预测的泵"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "target_seq": 2,
                    "complete": True,
                    "waited_seconds": 0.0,
                    "predictions": [
                        {
                            "pump_id": "P-101",
                            "prediction": {
                                "pump_id": "P-101",
                                "base_seq": 1,
                                "target_seq": 2,
                                "amplitude": 0.42,
                                "model_version": 1,
                                "created_at": "2026-12-06T00:00:00.000000+00:00",
                            },
                        },
                        {
                            "pump_id": "P-102",
                            "prediction": {
                                "pump_id": "P-102",
                                "base_seq": 1,
                                "target_seq": 2,
                                "amplitude": 0.37,
                                "model_version": 1,
                                "created_at": "2026-12-06T00:00:00.000000+00:00",
                            },
                        },
                    ],
                    "missing_pump_ids": [],
                }
            ]
        }
    }
