"""端到端行为测试（ASGI 进程内，另加一个真实 uvicorn 用例）。

覆盖：
1. 多泵合批、同泵按序推进、预测确定且非负
2. 缺号缓冲 -> 补报后续算
3. 迟到旧批次（重复/同序号异内容）不能复活或覆盖预测
4. 推理中更正：旧预测立即停供、按新读数续算、同批其他泵不受影响
5. 并发交错（in-flight）下更正与迟到批次的安全性
6. 同轮多泵对齐查询：齐备即返回、等待中补号/更正、超时只列缺预测的泵、
   只随所查预测唤醒、断开/取消释放等待资源、参数校验
7. 真实 uvicorn + 真实 TCP：断开等待中的查询后服务端及时释放等待资源
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.rnn import MODEL
from app.schemas import GroupQueryIn, SegmentIn
import app.store as store_module


@pytest.fixture()
def client() -> TestClient:
    # 用带 lifespan 的上下文管理器，让所有请求共享同一事件循环/门户，
    # 这样"等待中的查询"与处理上报的请求真正并发跑在同一循环里。
    with TestClient(app) as test_client:
        yield test_client


def _seg(pump: str, seq: int, value: float, n: int = 4) -> dict:
    return {"pump_id": pump, "seq": seq, "readings": [value] * n}


def _post_segments(client: TestClient, items: list[dict], batch_id: str | None = None):
    payload = {"segments": items}
    if batch_id:
        payload["batch_id"] = batch_id
    return client.post("/segments", json=payload)


def test_health_and_docs(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    docs = client.get("/docs")
    assert docs.status_code == 200
    openapi = client.get("/openapi.json").json()
    assert {"/segments", "/corrections", "/predictions/{pump_id}", "/missing/{pump_id}"} <= set(
        openapi["paths"]
    )


def test_batch_two_pumps_and_ordered_state(client: TestClient) -> None:
    r = _post_segments(
        client,
        [_seg("A", 1, 0.1), _seg("B", 1, 0.9)],
        batch_id="b1",
    )
    assert r.status_code == 200
    results = {(x["pump_id"], x["seq"]): x for x in r.json()["results"]}
    assert results[("A", 1)]["status"] == "applied"
    assert results[("B", 1)]["status"] == "applied"
    assert results[("A", 1)]["prediction"] is not None
    assert results[("A", 1)]["prediction"] >= 0

    # 模型确定性：同样的输入序列 -> 同样的预测
    preds_a = client.get("/predictions/A").json()
    preds_b = client.get("/predictions/B").json()
    assert len(preds_a) == len(preds_b) == 1
    assert preds_a[0]["base_seq"] == 1 and preds_a[0]["target_seq"] == 2
    assert preds_a[0]["amplitude"] != preds_b[0]["amplitude"]

    # 第二段入模后状态继续推进，预测追加而非覆盖
    r = _post_segments(client, [_seg("A", 2, 0.2)])
    assert r.json()["results"][0]["status"] == "applied"
    preds_a = client.get("/predictions/A").json()
    assert [p["base_seq"] for p in preds_a] == [1, 2]
    assert preds_a[1]["model_version"] > preds_a[0]["model_version"]

    # 与直接用模型手算的结果一致
    h = MODEL.initial_state()
    h, p1 = MODEL.step(h, [0.1] * 4)
    _, p2 = MODEL.step(h, [0.2] * 4)
    assert preds_a[0]["amplitude"] == pytest.approx(p1)
    assert preds_a[1]["amplitude"] == pytest.approx(p2)


def test_gap_buffers_and_backfill_resumes(client: TestClient) -> None:
    # 先到 1、3，缺 2
    r = _post_segments(client, [_seg("P", 1, 0.1), _seg("P", 3, 0.3)], "gap-1")
    statuses = {x["seq"]: x["status"] for x in r.json()["results"]}
    assert statuses[1] == "applied"
    assert statuses[3] == "buffered"

    missing = client.get("/missing/P").json()
    assert missing["next_expected_seq"] == 2
    assert missing["missing_seqs"] == [2]
    assert missing["buffered_seqs"] == [3]
    assert missing["waiting"] is True

    # 只有基于第 1 段的预测，第 3 段未入模
    preds = client.get("/predictions/P").json()
    assert [p["base_seq"] for p in preds] == [1]

    # 补报第 2 段：2、3 连续续算
    r = _post_segments(client, [_seg("P", 2, 0.2)], "backfill")
    item = r.json()["results"][0]
    assert item["status"] == "applied"
    preds = client.get("/predictions/P").json()
    assert [p["base_seq"] for p in preds] == [1, 2, 3]

    missing = client.get("/missing/P").json()
    assert missing["waiting"] is False
    assert missing["missing_seqs"] == []
    assert missing["buffered_seqs"] == []


def test_late_old_batch_cannot_revive_or_duplicate(client: TestClient) -> None:
    _post_segments(client, [_seg("L", 1, 0.1), _seg("L", 2, 0.2)], "orig")
    before = client.get("/predictions/L").json()

    # 迟到的完全相同批次：幂等 duplicate，预测不变
    r = _post_segments(client, [_seg("L", 1, 0.1), _seg("L", 2, 0.2)], "late-dup")
    assert all(x["status"] == "duplicate" for x in r.json()["results"])
    after = client.get("/predictions/L").json()
    assert before == after

    # 迟到的同序号异内容批次：stale 拒绝，旧预测原样保留，不产生新预测
    r = _post_segments(client, [_seg("L", 2, 0.99)], "late-diff")
    item = r.json()["results"][0]
    assert item["status"] == "stale"
    assert item["prediction"] is None
    assert client.get("/predictions/L").json() == before


def test_correction_invalidates_and_replays_other_pump_unaffected(client: TestClient) -> None:
    # 两台泵合批推进到第 3 段
    for seq, value in [(1, 0.1), (2, 0.2), (3, 0.3)]:
        _post_segments(
            client,
            [_seg("C", seq, value), _seg("D", seq, value + 0.5)],
            f"batch-{seq}",
        )
    old_c = client.get("/predictions/C").json()
    old_d = client.get("/predictions/D").json()
    assert [p["base_seq"] for p in old_c] == [1, 2, 3]

    # 推理中更正 C 的第 2 段
    r = client.post(
        "/corrections",
        json={"pump_id": "C", "seq": 2, "readings": [0.8, 0.8, 0.8, 0.8]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "corrected"
    # 从更正段（base_seq=2）起的旧预测全部停供
    assert body["invalidated_base_seqs"] == [2, 3]
    assert [p["base_seq"] for p in body["new_predictions"]] == [2, 3]

    current_c = client.get("/predictions/C").json()
    # base_seq=1 的旧预测保留；2、3 为重算后的新值
    assert [p["base_seq"] for p in current_c] == [1, 2, 3]
    assert current_c[0]["amplitude"] == old_c[0]["amplitude"]
    assert current_c[1]["amplitude"] != old_c[1]["amplitude"]
    assert current_c[2]["amplitude"] != old_c[2]["amplitude"]
    assert all(p["model_version"] > old_c[1]["model_version"] for p in current_c[1:])

    # 同批其他泵 D 的结果照常发布、丝毫不变
    assert client.get("/predictions/D").json() == old_d

    # 更正后，迟到的旧批次（旧读数）不能让旧预测复活
    r = _post_segments(client, [_seg("C", 2, 0.2)], "late-after-correction")
    assert r.json()["results"][0]["status"] == "stale"
    assert client.get("/predictions/C").json() == current_c

    # 用更正时返回的新预测与查询结果交叉核对
    assert [p["amplitude"] for p in body["new_predictions"]] == [
        p["amplitude"] for p in current_c[1:]
    ]


def test_correction_requires_known_segment(client: TestClient) -> None:
    r = client.post(
        "/corrections", json={"pump_id": "X", "seq": 1, "readings": [1.0]}
    )
    assert r.status_code == 404

    # 仅在缓冲中（未入模）的更正：直接替换缓冲，无预测可失效
    _post_segments(client, [_seg("X", 2, 0.2)])
    r = client.post(
        "/corrections", json={"pump_id": "X", "seq": 2, "readings": [0.9, 0.9]}
    )
    assert r.status_code == 200
    assert r.json()["status"] == "corrected"
    assert r.json()["invalidated_base_seqs"] == []

    # 补报第 1 段后，按更正后的第 2 段续算
    _post_segments(client, [_seg("X", 1, 0.1)])
    seqs = [p["base_seq"] for p in client.get("/predictions/X").json()]
    assert seqs == [1, 2]


def test_repeated_correction_is_idempotent(client: TestClient) -> None:
    _post_segments(client, [_seg("R", 1, 0.1), _seg("R", 2, 0.2)])
    payload = {"pump_id": "R", "seq": 1, "readings": [0.7, 0.7, 0.7, 0.7]}
    first = client.post("/corrections", json=payload).json()
    assert first["status"] == "corrected"
    second = client.post("/corrections", json=payload).json()
    assert second["status"] == "duplicate"
    assert second["invalidated_base_seqs"] == []
    # 预测值与首次更正后完全一致
    assert [p["amplitude"] for p in client.get("/predictions/R").json()] == [
        p["amplitude"] for p in first["new_predictions"]
    ]


def test_validation_errors(client: TestClient) -> None:
    bad_payloads = [
        {"segments": [{"pump_id": "V", "seq": 0, "readings": [0.1]}]},
        {"segments": [{"pump_id": "V", "seq": 1, "readings": []}]},
        # 非法 JSON 报文：请求体解析失败，同样返回 422
        '{"segments": [{"pump_id": "V", "seq": 1, "readings": [0.1, ]}]}',
    ]
    for payload in bad_payloads:
        if isinstance(payload, str):
            r = client.post(
                "/segments",
                content=payload,
                headers={"Content-Type": "application/json"},
            )
        else:
            r = client.post("/segments", json=payload)
        assert r.status_code == 422


def test_non_finite_readings_rejected_by_schema() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            SegmentIn(pump_id="V", seq=1, readings=[0.1, bad])


def test_correction_without_snapshot_returns_409_and_keeps_state(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(store_module, "MAX_SNAPSHOTS", 2)
    for seq in range(1, 5):
        _post_segments(client, [_seg("K", seq, 0.1 * seq)])
    preds_before = client.get("/predictions/K").json()

    r = client.post(
        "/corrections", json={"pump_id": "K", "seq": 1, "readings": [0.9] * 4}
    )
    assert r.status_code == 409
    # 防护在失效之前生效：预测一条不少、原样保留
    assert client.get("/predictions/K").json() == preds_before


def test_concurrent_interleaving_correction_and_late_batch(client: TestClient) -> None:
    """in-flight 场景：更正与迟到旧批次并发交错，旧预测不得复活。"""
    _post_segments(
        client,
        [_seg("F", 1, 0.1), _seg("F", 2, 0.2), _seg("F", 3, 0.3)],
    )
    snapshot_before = client.get("/predictions/F").json()

    async def scenario() -> tuple[list[int], list[dict]]:
        def do_correction() -> object:
            return client.post(
                "/corrections",
                json={"pump_id": "F", "seq": 2, "readings": [0.6] * 4},
            )

        def do_late() -> object:
            return _post_segments(client, [_seg("F", 2, 0.2)], "late-race")

        def do_more_late() -> object:
            return _post_segments(
                client, [_seg("F", 1, 0.1), _seg("F", 3, 0.3)], "late-race-2"
            )

        results = await asyncio.gather(
            asyncio.to_thread(do_correction),
            asyncio.to_thread(do_late),
            asyncio.to_thread(do_more_late),
        )
        responses = list(results)
        return [r.status_code for r in responses], [  # type: ignore[attr-defined]
            r.json() for r in responses if r.status_code == 200  # type: ignore[attr-defined]
        ]

    statuses, bodies = asyncio.run(scenario())
    assert statuses == [200, 200, 200]

    final_preds = client.get("/predictions/F").json()
    assert [p["base_seq"] for p in final_preds] == [1, 2, 3]
    # 无论交错顺序如何，最终状态都等价于"更正已生效 + 旧批次全部被拒/幂等"
    assert final_preds[0]["amplitude"] == snapshot_before[0]["amplitude"]
    assert final_preds[1]["amplitude"] != snapshot_before[1]["amplitude"]
    assert final_preds[2]["amplitude"] != snapshot_before[2]["amplitude"]

    # 旧预测值在任何时刻的查询结果中都不应再出现（只比较 2、3 段）
    old_values = {p["base_seq"]: p["amplitude"] for p in snapshot_before[1:]}
    new_values = {p["base_seq"]: p["amplitude"] for p in final_preds[1:]}
    assert old_values.keys() == new_values.keys()
    assert all(old_values[k] != new_values[k] for k in old_values)


# ---------------------------------------------------------------------------
# 同轮多泵对齐查询 /predictions/group-query
# ---------------------------------------------------------------------------

def _group(
    client: TestClient,
    pumps: list[str],
    target: int,
    wait: float,
) -> dict:
    r = client.post(
        "/predictions/group-query",
        json={
            "pump_ids": pumps,
            "target_seq": target,
            "max_wait_seconds": wait,
        },
    )
    assert r.status_code == 200, r.text
    return r.json()


async def _group_async(
    pumps: list[str], target: int, wait: float
) -> dict:
    import httpx

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
        r = await ac.post(
            "/predictions/group-query",
            json={
                "pump_ids": pumps,
                "target_seq": target,
                "max_wait_seconds": wait,
            },
        )
        assert r.status_code == 200, r.text
        return r.json()


async def _post_async(path: str, payload: dict) -> dict:
    import httpx

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
        r = await ac.post(path, json=payload)
        assert r.status_code == 200, r.text
        return r.json()


def test_group_query_metadata_and_immediate_complete(client: TestClient) -> None:
    _post_segments(
        client,
        [_seg("G1", 1, 0.1), _seg("G2", 1, 0.2), _seg("G3", 1, 0.3)],
        "g-immediate",
    )
    openapi = client.get("/openapi.json").json()
    assert "/predictions/group-query" in openapi["paths"]

    body = _group(client, ["G1", "G2", "G3"], 2, 5.0)
    assert body["complete"] is True
    assert body["missing_pump_ids"] == []
    assert [x["pump_id"] for x in body["predictions"]] == ["G1", "G2", "G3"]
    assert body["waited_seconds"] < 1.0
    # 整组预测都基于 target_seq-1 段、目标段一致，振幅与单泵查询一致
    singles = {p: client.get(f"/predictions/{p}").json() for p in ("G1", "G2", "G3")}
    for item in body["predictions"]:
        pred = item["prediction"]
        assert pred["base_seq"] == 1 and pred["target_seq"] == 2
        assert pred["amplitude"] == singles[item["pump_id"]][0]["amplitude"]
    # 不同泵同目标段的预测是不同值（不是复制同一条）
    assert len({x["prediction"]["amplitude"] for x in body["predictions"]}) == 3


def test_group_query_timeout_lists_only_missing_pumps(client: TestClient) -> None:
    # G4 已入模到 2 段（目标段 2、3 都有有效预测）；
    # G5 只入模第 1 段（目标段 2 有效、3 缺）；G6 还未上报过（都缺）。
    _post_segments(client, [_seg("G4", 1, 0.1), _seg("G4", 2, 0.2)], "g-ready")
    _post_segments(client, [_seg("G5", 1, 0.5)], "g-only-one")

    before = time.monotonic()
    body = _group(client, ["G4", "G5", "G6"], 3, 0.25)
    elapsed = time.monotonic() - before
    assert body["complete"] is False
    assert body["predictions"] == []
    assert body["missing_pump_ids"] == ["G5", "G6"]
    assert 0.2 <= elapsed < 2.0, elapsed
    assert body["waited_seconds"] >= 0.2
    # 超时只列缺预测的泵，已齐的 G4 不重复列出
    assert store_module.store.waiting_signal_count() == 0

    # 等待 0 秒 = 不等待，直接按快照判定（目标段 2 对 G5 是有效的）
    body = _group(client, ["G4", "G5"], 2, 0.0)
    assert body["complete"] is True
    body = _group(client, ["G4", "G5"], 3, 0.0)
    assert body["complete"] is False and body["missing_pump_ids"] == ["G5"]
    body = _group(client, ["G4"], 3, 0.0)
    assert body["complete"] is True


@pytest.mark.anyio
async def test_group_query_wakes_only_for_queried_predictions() -> None:
    """等待中只随所查预测变化重新核对，无关泵的动静不应唤醒/提前返回。"""

    _post_segments(TestClient(app), [_seg("Q1", 1, 0.1)], "q-init")
    # 目标段 2：Q1 已齐，Q2 缺；查询会进入等待
    query_task = asyncio.create_task(_group_async(["Q1", "Q2"], 2, 5.0))
    await asyncio.sleep(0.1)
    assert not query_task.done()
    assert store_module.store.waiting_signal_count() >= 1

    # 与所查目标段无关：另一台泵上报、Q1 上报更高的段，都不应唤醒本次等待
    await _post_async("/segments", {"segments": [_seg("Q9", 1, 0.9)]})
    await _post_async("/segments", {"segments": [_seg("Q1", 2, 0.2)]})
    await asyncio.sleep(0.1)
    assert not query_task.done()

    # 所查的 Q2 目标段预测出现：立即唤醒并整组返回
    started = time.monotonic()
    await _post_async("/segments", {"segments": [_seg("Q2", 1, 0.2)]})
    body = await asyncio.wait_for(query_task, timeout=2.0)
    assert time.monotonic() - started < 1.0
    assert body["complete"] is True
    assert [x["pump_id"] for x in body["predictions"]] == ["Q1", "Q2"]
    # Q1 的整组值取目标段 2 的有效预测（其第 1 段产生的那条）
    preds_q1 = TestClient(app).get("/predictions/Q1").json()
    assert body["predictions"][0]["prediction"]["amplitude"] == preds_q1[0]["amplitude"]
    assert store_module.store.waiting_signal_count() == 0


@pytest.mark.anyio
async def test_group_query_wakes_on_backfill_while_waiting() -> None:
    _post_segments(TestClient(app), [_seg("W3", 1, 0.3)], "w3-first")

    async def backfill() -> None:
        await asyncio.sleep(0.2)
        await _post_async("/segments", {"segments": [_seg("W4", 1, 0.4)]})

    body, _ = await asyncio.gather(
        _group_async(["W3", "W4"], 2, 5.0),
        backfill(),
    )
    assert body["complete"] is True
    assert body["missing_pump_ids"] == []
    assert [x["pump_id"] for x in body["predictions"]] == ["W3", "W4"]
    assert body["waited_seconds"] < 3.0


@pytest.mark.anyio
async def test_group_query_takes_corrected_value_when_waiting() -> None:
    """等待中先就绪的预测被更正替换，整组结果须取更正后的有效值。"""
    _post_segments(
        TestClient(app),
        [_seg("Y1", 1, 0.1), _seg("Y1", 2, 0.2), _seg("Y2", 1, 0.2)],
        "y-init",
    )
    before = await _group_async(["Y1", "Y2"], 3, 0.0)
    # 等待前：Y1 的目标段 3 已就绪，Y2 缺 -> 不齐
    assert before["complete"] is False
    assert before["missing_pump_ids"] == ["Y2"]
    old_y1_target3 = TestClient(app).get("/predictions/Y1").json()[1]["amplitude"]

    async def correct_then_backfill() -> None:
        # 查询等的是 Y2 的目标段 3（Y2 只有第 1 段）；等待期间先更正
        # 已就绪的 Y1 第 1 段（Y1 目标段 3 的有效值随之被重算），
        # 再补 Y2 第 2 段让整组齐备。
        await asyncio.sleep(0.15)
        await _post_async(
            "/corrections",
            {"pump_id": "Y1", "seq": 1, "readings": [0.9, 0.9, 0.9]},
        )
        await asyncio.sleep(0.1)
        await _post_async("/segments", {"segments": [_seg("Y2", 2, 0.5)]})

    body, _ = await asyncio.gather(
        _group_async(["Y1", "Y2"], 3, 5.0),
        correct_then_backfill(),
    )
    assert body["complete"] is True
    assert body["waited_seconds"] >= 0.15
    new_y1 = body["predictions"][0]["prediction"]
    # Y1 目标段 3 在更正前已就绪，但更正后其有效值被重算替换；
    # 整组返回的是更正后的有效值，而不是更正前的陈旧值。
    assert new_y1["target_seq"] == 3
    assert new_y1["amplitude"] != old_y1_target3
    settled = TestClient(app).get("/predictions/Y1").json()
    assert new_y1["amplitude"] == settled[1]["amplitude"]
    # 与单泵查询一致，且 Y2 为补报后算出的值
    assert body["predictions"][1]["prediction"]["amplitude"] == (
        TestClient(app).get("/predictions/Y2").json()[1]["amplitude"]
    )


@pytest.mark.anyio
async def test_group_query_cancel_releases_waiting_resources() -> None:
    _post_segments(TestClient(app), [_seg("Z1", 1, 0.1)], "z-init")

    async def scenario() -> None:
        task = asyncio.create_task(_group_async(["Z1", "Z2"], 3, 30.0))
        await asyncio.sleep(0.15)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    await scenario()
    # 取消（等价于客户端断开）后，等待者与信号都被释放，不残留
    assert store_module.store.waiting_signal_count() == 0


def test_group_query_validation(client: TestClient) -> None:
    bad = [
        {"pump_ids": [], "target_seq": 2, "max_wait_seconds": 1},
        {"pump_ids": ["V"], "target_seq": 1, "max_wait_seconds": 1},
        {"pump_ids": ["V"], "target_seq": 2, "max_wait_seconds": -1},
        {"pump_ids": ["V"], "target_seq": 2, "max_wait_seconds": 10_000},
    ]
    for payload in bad:
        r = client.post("/predictions/group-query", json=payload)
        assert r.status_code == 422, payload

    with pytest.raises(ValidationError):
        GroupQueryIn(pump_ids=["V"], target_seq=2, max_wait_seconds=float("nan"))

    # 重复泵号去重，返回顺序按首次出现
    _post_segments(client, [_seg("DUP", 1, 0.1)], "dup")
    body = _group(client, ["DUP", "DUP"], 2, 0.0)
    assert [x["pump_id"] for x in body["predictions"]] == ["DUP"]


@pytest.mark.anyio
async def test_group_query_client_disconnect_releases_waiter() -> None:
    """等待中的请求断开连接，应立刻结束并释放等待资源，而不是等满最长等待。"""
    _post_segments(TestClient(app), [_seg("DC1", 1, 0.1)], "dc-init")
    payload = json.dumps(
        {"pump_ids": ["DC1", "DC2"], "target_seq": 2, "max_wait_seconds": 30}
    ).encode()

    body_sent = False
    disconnected = False

    async def receive() -> dict:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        return (
            {"type": "http.disconnect"}
            if disconnected
            else {"type": "http.request", "body": b"", "more_body": True}
        )

    sent: list[dict] = []

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/predictions/group-query",
        "raw_path": b"/predictions/group-query",
        "root_path": "",
        "scheme": "http",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("test", 1),
        "server": ("test", 2),
    }

    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.sleep(0.3)
    assert not task.done(), task.exception()
    assert store_module.store.waiting_signal_count() >= 1
    disconnected = True
    started = time.monotonic()
    await asyncio.wait_for(task, timeout=3.0)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, elapsed
    assert store_module.store.waiting_signal_count() == 0
    assert any(m["type"] == "http.response.start" for m in sent)


@pytest.mark.anyio
async def test_group_query_only_exists_while_waiting() -> None:
    """等待资源按需创建、用完即释放，不随历史查询数量累积。"""
    live = store_module.store
    _post_segments(TestClient(app), [_seg("S1", 1, 0.1)], "s-init")
    assert live.waiting_signal_count() == 0
    # 齐备的查询根本不会创建信号
    await _group_async(["S1"], 2, 0.0)
    assert live.waiting_signal_count() == 0
    # 有等待中的查询时才存在信号
    task = asyncio.create_task(_group_async(["S1", "S2"], 2, 3.0))
    await asyncio.sleep(0.1)
    assert live.waiting_signal_count() == 2  # 每个被查泵一个信号
    await _post_async("/segments", {"segments": [_seg("S2", 1, 0.2)]})
    await task
    assert live.waiting_signal_count() == 0


# ---------------------------------------------------------------------------
# 与真实 uvicorn 一致的 HTTP 服务器下验证等待行为（连接断开、持久等待）
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def live_server():
    """在后台线程里跑真实 uvicorn，用真实 TCP 验证断连与并发行为。"""
    import socket
    import threading
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(100):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        raise RuntimeError("uvicorn 未能在 5 秒内启动")

    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


def _http(method: str, url: str, payload: dict | None = None, timeout: float = 10) -> dict:
    import httpx

    r = httpx.request(method, url, json=payload, timeout=timeout)
    assert r.status_code == 200, r.text
    return r.json()


def test_disconnect_against_real_server(live_server: str) -> None:
    """真实 TCP 断开后，服务端不等满最长等待，等待资源随即释放。"""
    import http.client
    import socket as socketlib

    _http(
        "POST",
        f"{live_server}/segments",
        {"segments": [_seg("LIVE1", 1, 0.1)]},
    )
    host, port = live_server.replace("http://", "").split(":")
    body = json.dumps(
        {"pump_ids": ["LIVE1", "LIVE2"], "target_seq": 2, "max_wait_seconds": 30}
    ).encode()
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    conn.request(
        "POST",
        "/predictions/group-query",
        body=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
    )
    time.sleep(0.4)
    # 真实断开：直接关掉底层 socket，不读响应
    conn.sock.shutdown(socketlib.SHUT_RDWR)
    conn.close()
    started = time.monotonic()
    live = store_module.store
    # 断开后服务端应在 1 秒内发现并释放；最长等待是 30 秒，若未释放这里会超时
    while live.waiting_signal_count() > 0 and time.monotonic() - started < 3.0:
        time.sleep(0.05)
    assert live.waiting_signal_count() == 0
    # 服务仍然可用
    res = _http(
        "POST",
        f"{live_server}/predictions/group-query",
        {"pump_ids": ["LIVE1"], "target_seq": 2, "max_wait_seconds": 0},
    )
    assert res["complete"] is True
