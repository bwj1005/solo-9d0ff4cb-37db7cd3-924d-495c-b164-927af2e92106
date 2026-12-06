"""每台泵的有序状态机：缺号缓冲、补报续算、更正失效与重放。

并发模型：FastAPI 路由为 async，内存状态仅在事件循环线程中访问；对同一台
泵的操作再用 asyncio.Lock 串行化，保证"按序传递模型状态"。不同泵持不同锁，
可以真正合批并发处理。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .rnn import MODEL

MAX_SNAPSHOTS = 10_000  # 每台泵保留的入段前隐状态上限，防止无界增长


class SnapshotUnavailableError(RuntimeError):
    """请求更正的片段过早，其入模前隐状态快照已被上限回收。"""


class PredictionSignal:
    """按"泵 + 目标段"粒度广播预测变化，只唤醒查该目标段的等待者。

    每次变化换一个新的 Event：等待者先记录自己看到的 Event，再在它上面
    等待，醒来后重新核对状态。没有等待者时 store 会删除信号，等待资源
    不会累积。
    """

    __slots__ = ("event", "waiters")

    def __init__(self) -> None:
        self.event = asyncio.Event()
        self.waiters = 0

    def notify(self) -> None:
        token = self.event
        self.event = asyncio.Event()
        token.set()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def content_hash(readings: list[float]) -> str:
    """读数内容指纹：同指纹即同数据，用于幂等与迟到/陈旧批次识别。"""
    payload = json.dumps(readings, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _prediction_dto(pump_id: str, rec: "PredictionRecord") -> dict[str, Any]:
    return {
        "pump_id": pump_id,
        "base_seq": rec.base_seq,
        "target_seq": rec.base_seq + 1,
        "amplitude": rec.amplitude,
        "model_version": rec.model_version,
        "created_at": rec.created_at,
    }


@dataclass
class SegmentRecord:
    seq: int
    readings: list[float]
    content_hash: str
    model_version: int
    ingested_at: str


@dataclass
class PredictionRecord:
    base_seq: int
    amplitude: float
    model_version: int
    created_at: str
    active: bool = True
    superseded_by_version: int | None = None
    superseded_at: str | None = None


@dataclass
class PumpState:
    pump_id: str
    # 已受理并已喂入模型的连续前缀：seq -> 记录（seq 从 1 连续无缺号）
    applied: dict[int, SegmentRecord] = field(default_factory=dict)
    # 因缺号暂不能入模的片段（next_expected 之后的）
    buffered: dict[int, SegmentRecord] = field(default_factory=dict)
    # 当前对外有效的预测：base_seq -> 记录
    predictions: dict[int, PredictionRecord] = field(default_factory=dict)
    # 被更正淘汰的历史预测（仅留档，绝不对外返回）
    prediction_history: list[PredictionRecord] = field(default_factory=list)
    # seq -> 应用该段"之前"的隐状态快照，用于更正后重放
    snapshots: dict[int, np.ndarray] = field(default_factory=dict)
    hidden: np.ndarray = field(default_factory=MODEL.initial_state)
    model_version: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def next_expected_seq(self) -> int:
        return len(self.applied) + 1


class PumpStore:
    def __init__(self) -> None:
        self._pumps: dict[str, PumpState] = {}
        self._guard = asyncio.Lock()  # 仅保护泵表本身的创建
        # (pump_id, target_seq) -> 预测变化信号；只在有等待者时存在
        self._signals: dict[tuple[str, int], PredictionSignal] = {}

    async def _get_pump(self, pump_id: str) -> PumpState:
        async with self._guard:
            state = self._pumps.get(pump_id)
            if state is None:
                state = PumpState(pump_id=pump_id)
                self._pumps[pump_id] = state
            return state

    def _signal_for(self, pump_id: str, target_seq: int) -> PredictionSignal:
        key = (pump_id, target_seq)
        signal = self._signals.get(key)
        if signal is None:
            signal = PredictionSignal()
            self._signals[key] = signal
        return signal

    def _notify(self, events: Sequence[tuple[str, int]]) -> None:
        """广播预测变化；events 为 (pump_id, target_seq) 元组集合。

        变化的种类：新预测产生、预测因更正被停供、预测被重算替换。三类都会
        改变"该目标段当前是否有有效预测/有效值是多少"，所以一律通知。
        只推进与本次变化相关的目标段，无等待者的信号不会被创建。
        """
        for key in events:
            signal = self._signals.get(key)
            if signal is not None:
                signal.notify()

    def _forget_signal_if_idle(self, pump_id: str, target_seq: int) -> None:
        key = (pump_id, target_seq)
        signal = self._signals.get(key)
        if signal is not None and signal.waiters == 0:
            del self._signals[key]

    def waiting_signal_count(self) -> int:
        """当前存活的等待信号数（含暂时没有等待者的过渡状态），供测试核对资源释放。"""
        return len(self._signals)

    def waiting_query_count(self) -> int:
        """当前正在等待的查询数（每个信号按挂在其上的等待者计数）。"""
        return sum(signal.waiters for signal in self._signals.values())

    def list_pumps(self) -> list[PumpState]:
        return list(self._pumps.values())

    def get_pump(self, pump_id: str) -> PumpState | None:
        return self._pumps.get(pump_id)

    # ------------------------------------------------------------------
    def _apply_available_prefix(
        self, state: PumpState
    ) -> tuple[list[PredictionRecord], list[tuple[str, int]]]:
        """从 next_expected 开始，把所有连续到号的缓冲/新片段按序喂入模型。

        返回 (新预测列表, 需要通知的目标段)。
        """
        produced: list[PredictionRecord] = []
        while state.next_expected_seq in state.buffered:
            seq = state.next_expected_seq
            record = state.buffered.pop(seq)

            state.snapshots[seq] = state.hidden.copy()
            state.hidden, amplitude = MODEL.step(state.hidden, record.readings)
            state.applied[seq] = record
            state.model_version += 1

            pred = PredictionRecord(
                base_seq=seq,
                amplitude=amplitude,
                model_version=state.model_version,
                created_at=_now_iso(),
            )
            state.predictions[seq] = pred
            produced.append(pred)
        self._trim_snapshots(state)
        events = [(state.pump_id, rec.base_seq + 1) for rec in produced]
        return produced, events

    @staticmethod
    def _trim_snapshots(state: PumpState) -> None:
        if len(state.snapshots) <= MAX_SNAPSHOTS:
            return
        # 最早的序号先淘汰；seq=1 之后的旧快照更正时也很少再需要
        stale = sorted(state.snapshots)[: len(state.snapshots) - MAX_SNAPSHOTS]
        for seq in stale:
            del state.snapshots[seq]

    # ------------------------------------------------------------------
    async def ingest(
        self, pump_id: str, seq: int, readings: list[float]
    ) -> dict[str, Any]:
        """受理一个片段；返回路由需要的结果字典。"""
        state = await self._get_pump(pump_id)
        async with state.lock:
            digest = content_hash(readings)
            now = _now_iso()
            record = SegmentRecord(
                seq=seq,
                readings=list(readings),
                content_hash=digest,
                model_version=state.model_version,
                ingested_at=now,
            )

            existing = state.applied.get(seq)
            if existing is not None:
                if existing.content_hash == digest:
                    return {
                        "status": "duplicate",
                        "prediction": None,
                        "detail": "与已受理片段内容一致，幂等忽略（迟到批次不会重复入模）",
                    }
                # 同序号不同内容走普通上报通道即视为陈旧数据：必须走 /corrections
                # 才能替换，旧预测不会因此复活或被覆盖。
                return {
                    "status": "stale",
                    "prediction": None,
                    "detail": "该序号已受理且内容不同，普通上报拒绝；更正请调用 /corrections",
                }

            pending = state.buffered.get(seq)
            if pending is not None:
                if pending.content_hash == digest:
                    return {
                        "status": "duplicate",
                        "prediction": None,
                        "detail": "片段已在缺号缓冲中等待，内容一致，幂等忽略",
                    }
                # 缓冲中的同序号片段可被直接替换（尚未入模，不产生过预测）
                state.buffered[seq] = record
                return {
                    "status": "buffered",
                    "prediction": None,
                    "detail": f"已更新缓冲片段，等待第 {state.next_expected_seq} 段补报",
                }

            if seq < state.next_expected_seq:
                # 理论上被前面的 applied 分支覆盖，防御性返回
                return {
                    "status": "stale",
                    "prediction": None,
                    "detail": "序号早于下一期望序号且未命中已受理记录，按陈旧数据拒绝",
                }

            state.buffered[seq] = record
            produced, events = self._apply_available_prefix(state)
            if produced:
                self._notify(events)
                latest = produced[-1]
                applied_seqs = [p.base_seq for p in produced]
                if len(produced) == 1:
                    detail = f"第 {seq} 段已入模，模型状态按序推进"
                else:
                    detail = (
                        f"补报后连续入模第 {applied_seqs[0]}..{applied_seqs[-1]} 段"
                    )
                return {
                    "status": "applied",
                    "prediction": latest.amplitude,
                    "detail": detail,
                }
            return {
                "status": "buffered",
                "prediction": None,
                "detail": (
                    f"第 {seq} 段已缓冲；缺第 {state.next_expected_seq} 段，"
                    "等待补报后再续算"
                ),
            }

    # ------------------------------------------------------------------
    async def correct(
        self, pump_id: str, seq: int, readings: list[float]
    ) -> dict[str, Any] | None:
        """受理更正：停供旧预测、替换读数、从更正段起按新读数续算。"""
        state = await self._get_pump(pump_id)
        async with state.lock:
            old = state.applied.get(seq)
            if old is None:
                if seq in state.buffered:
                    # 尚未入模：直接替换缓冲，不涉及预测失效
                    digest = content_hash(readings)
                    if state.buffered[seq].content_hash == digest:
                        return {
                            "status": "duplicate",
                            "invalidated_base_seqs": [],
                            "new_predictions": [],
                            "model_version": state.model_version,
                            "detail": "缓冲片段内容一致，无需更正",
                        }
                    state.buffered[seq] = SegmentRecord(
                        seq=seq,
                        readings=list(readings),
                        content_hash=digest,
                        model_version=state.model_version,
                        ingested_at=_now_iso(),
                    )
                    return {
                        "status": "corrected",
                        "invalidated_base_seqs": [],
                        "new_predictions": [],
                        "model_version": state.model_version,
                        "detail": "片段尚未入模，已直接替换缓冲内容",
                    }
                return None  # 路由层转 404

            digest = content_hash(readings)
            if old.content_hash == digest:
                return {
                    "status": "duplicate",
                    "invalidated_base_seqs": [],
                    "new_predictions": [],
                    "model_version": state.model_version,
                    "detail": "更正内容与原读数一致，幂等忽略",
                }

            # 先确认可回滚，再做任何失效操作，避免"停供后报错"的中间态
            if seq not in state.snapshots:
                raise SnapshotUnavailableError(
                    f"泵 {pump_id} 第 {seq} 段的入模前快照已被回收，"
                    "无法回滚重算；请在快照保留窗口内更正，或重新全量上报"
                )

            # 1) 立即停供从更正段起产生的全部旧预测
            now = _now_iso()
            invalidated = sorted(s for s in state.predictions if s >= seq)
            invalidated_targets = [(pump_id, base + 1) for base in invalidated]
            for base in invalidated:
                rec = state.predictions.pop(base)
                rec.active = False
                rec.superseded_at = now
                rec.superseded_by_version = state.model_version + 1
                state.prediction_history.append(rec)

            # 2) 回滚模型状态到更正段之前；更正段之后的原片段退回缓冲，
            #    稍后与新读数一起按序重新喂入，避免数据丢失
            state.hidden = state.snapshots[seq].copy()
            affected = sorted(s for s in state.applied if s >= seq)
            for s in affected:
                record = state.applied.pop(s)
                state.snapshots.pop(s, None)
                if s != seq:
                    state.buffered[s] = record

            # 3) 放入新读数，连同后续原片段按序重新喂入
            state.buffered[seq] = SegmentRecord(
                seq=seq,
                readings=list(readings),
                content_hash=digest,
                model_version=state.model_version,
                ingested_at=now,
            )
            new_records, events = self._apply_available_prefix(state)
            new_predictions = [
                _prediction_dto(pump_id, rec) for rec in new_records
            ]
            # 停供事件也在其中：目标段从"有有效预测"变成"暂无有效预测"，
            # 等待同一目标段的查询必须被唤醒重新核对；重算替换同样必须唤醒。
            # 通知放在同步块内完成，等待者只会在本次更正全部算完后才查看状态，
            # 永远读不到"停供了一半"的中间态。
            self._notify(invalidated_targets + events)
            return {
                "status": "corrected",
                "invalidated_base_seqs": invalidated,
                "new_predictions": new_predictions,
                "model_version": state.model_version,
                "detail": (
                    f"已替换第 {seq} 段并续算至第 {state.next_expected_seq - 1} 段；"
                    f"失效旧预测 {len(invalidated)} 条，新预测 {len(new_records)} 条"
                ),
            }

    # ------------------------------------------------------------------
    def active_predictions(self, pump_id: str) -> list[dict[str, Any]]:
        state = self.get_pump(pump_id)
        if state is None:
            return []
        return [
            _prediction_dto(pump_id, state.predictions[seq])
            for seq in sorted(state.predictions)
        ]

    def missing(self, pump_id: str) -> dict[str, Any] | None:
        state = self.get_pump(pump_id)
        if state is None:
            return None
        if not state.buffered:
            missing: list[int] = []
        else:
            upper = max(state.buffered)
            missing = [
                s
                for s in range(state.next_expected_seq, upper + 1)
                if s not in state.buffered
            ]
        return {
            "pump_id": pump_id,
            "next_expected_seq": state.next_expected_seq,
            "missing_seqs": missing,
            "buffered_seqs": sorted(state.buffered),
            "waiting": bool(state.buffered),
        }

    def status(self, pump_id: str) -> dict[str, Any] | None:
        state = self.get_pump(pump_id)
        if state is None:
            return None
        latest = (
            _prediction_dto(pump_id, state.predictions[max(state.predictions)])
            if state.predictions
            else None
        )
        return {
            "pump_id": pump_id,
            "next_expected_seq": state.next_expected_seq,
            "applied_count": len(state.applied),
            "buffered_count": len(state.buffered),
            "active_prediction_count": len(state.predictions),
            "model_version": state.model_version,
            "waiting": bool(state.buffered),
            "latest_prediction": latest,
        }

    # ------------------------------------------------------------------
    # 同轮多泵预测的对齐查询
    # ------------------------------------------------------------------
    def group_snapshot(
        self, pump_ids: Sequence[str], target_seq: int
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """一次同步读出该目标段的有效预测快照。

        返回 (齐备的 pump_id -> 预测 DTO 映射, 缺预测的 pump_id 列表)。
        只读事件循环线程内的一致快照，不会看到"更正失效了一半"的中间态。
        """
        complete: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for pump_id in pump_ids:
            state = self._pumps.get(pump_id)
            # 有效预测只可能来自 base_seq = target_seq - 1；已失效的旧预测
            # 会从 predictions 中移除，因此这里绝不会把停供值当成有效值。
            record = (
                state.predictions.get(target_seq - 1) if state is not None else None
            )
            if record is None or not record.active:
                missing.append(pump_id)
            else:
                complete[pump_id] = _prediction_dto(pump_id, record)
        return complete, missing

    async def await_group(
        self,
        pump_ids: Sequence[str],
        target_seq: int,
        max_wait_seconds: float,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> dict[str, Any]:
        """等待整组齐备；只随所查预测变化重新核对，到期/断连即释放等待。

        - 每个被查泵的 target_seq 都有一个独立信号；等待时同时等所有这些
          信号，任一所查预测新增、更正替换或失效停供都会立刻醒来重查。
        - 与所查目标段无关的上报/更正不会唤醒本查询。
        - 到期、客户端断开或异常退出时，在 finally 里注销等待者并删除无人
          等待的信号，不残留等待资源。
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max_wait_seconds
        started = loop.time()

        def elapsed() -> float:
            return round(loop.time() - started, 3)

        def complete_result() -> dict[str, Any] | None:
            complete, missing = self.group_snapshot(pump_ids, target_seq)
            if missing:
                return None
            return {
                "target_seq": target_seq,
                "complete": True,
                "waited_seconds": elapsed(),
                "predictions": [
                    {"pump_id": p, "prediction": complete[p]} for p in pump_ids
                ],
                "missing_pump_ids": [],
            }

        # 首次核对是同步的：已经齐备就直接返回，不创建任何等待信号。
        result = complete_result()
        if result is not None:
            return result

        signals = [self._signal_for(p, target_seq) for p in pump_ids]
        for signal in signals:
            signal.waiters += 1
        try:
            while True:
                result = complete_result()
                if result is not None:
                    return result
                _, missing = self.group_snapshot(pump_ids, target_seq)

                remaining = deadline - loop.time()
                if remaining <= 0:
                    return {
                        "target_seq": target_seq,
                        "complete": False,
                        "waited_seconds": elapsed(),
                        "predictions": [],
                        "missing_pump_ids": missing,
                    }

                # 记下当前各信号的事件；即便通知恰好发生在检查之间，事件也
                # 早已置位，下一次 wait 会立刻返回，不会睡过一轮变化。
                tokens = [s.event for s in signals]

                async def wait_change() -> bool:
                    """等待一次变化/到期/断开；返回 True 表示客户端已断开。"""
                    wake_tasks = [asyncio.create_task(token.wait()) for token in tokens]

                    async def watch_disconnect() -> bool:
                        # is_disconnected() 自身不阻塞（内部即时取消），按固定
                        # 间隔轮询；只有真的收到断开消息才返回 True。
                        while True:
                            if await is_disconnected():
                                return True
                            await asyncio.sleep(0.25)

                    watcher = (
                        asyncio.create_task(watch_disconnect())
                        if is_disconnected is not None
                        else None
                    )
                    tasks = set(wake_tasks) | ({watcher} if watcher else set())
                    try:
                        done, _ = await asyncio.wait(
                            tasks,
                            timeout=remaining,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        for task in tasks:
                            task.cancel()
                        # 取消后确保任务收尾，避免 "Task was destroyed" 噪声
                        await asyncio.gather(*tasks, return_exceptions=True)
                    return bool(
                        watcher is not None
                        and watcher.done()
                        and not watcher.cancelled()
                        and watcher.result()
                    )

                if await wait_change():
                    # 客户端已断开：没有人再收响应，立即返回（finally 释放等待资源）
                    return {
                        "target_seq": target_seq,
                        "complete": False,
                        "waited_seconds": round(loop.time() - started, 3),
                        "predictions": [],
                        "missing_pump_ids": missing,
                    }
        finally:
            for signal in signals:
                signal.waiters -= 1
            for pump_id in pump_ids:
                self._forget_signal_if_idle(pump_id, target_seq)


# 进程级单例（单 uvicorn worker；内存态，重启清空）
store = PumpStore()
