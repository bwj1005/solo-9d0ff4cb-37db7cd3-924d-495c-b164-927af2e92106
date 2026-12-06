#!/usr/bin/env python3
"""端到端冒烟脚本（仅用标准库，可直接在容器或宿主机上跑）。

用法：
    python scripts/smoke_test.py [BASE_URL]

覆盖需求主线：
  1. 多泵合批上报、按序产生预测
  2. 缺号缓冲 + 补报续算
  3. 迟到旧批次（重复 / 同序号异内容）不能复活旧预测
  4. 推理中更正：旧预测立即停供、按新读数续算，同批其他泵不受影响
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
PASS = 0


def call(method: str, path: str, payload: dict | None = None, timeout: float = 5) -> tuple[int, dict]:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def group(pumps: list[str], target: int, wait: float, timeout: float = 30) -> tuple[int, dict]:
    return call(
        "POST",
        "/predictions/group-query",
        {"pump_ids": pumps, "target_seq": target, "max_wait_seconds": wait},
        timeout=timeout,
    )


def later(delay: float, fn) -> threading.Thread:
    """在后台线程里延迟执行 fn，用于构造"查询等待中数据才到"的真实并发。"""
    def run() -> None:
        time.sleep(delay)
        fn()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def check(name: str, condition: bool, extra: object = "") -> None:
    global PASS
    assert condition, f"断言失败: {name} {extra}"
    PASS += 1
    print(f"  ✓ {name}")


def seg(pump: str, seq: int, value: float, n: int = 4) -> dict:
    return {"pump_id": pump, "seq": seq, "readings": [value] * n}


def main() -> None:
    print(f"目标服务: {BASE}")
    status, body = call("GET", "/health")
    check("健康检查", status == 200 and body["status"] == "ok")

    print("[1] 多泵合批上报")
    status, body = call(
        "POST",
        "/segments",
        {"batch_id": "smoke-1", "segments": [seg("A", 1, 0.1), seg("B", 1, 0.9)]},
    )
    check("合批 200", status == 200)
    check("两台泵均 applied", all(r["status"] == "applied" for r in body["results"]))
    check("预测非负", all(r["prediction"] is not None and r["prediction"] >= 0 for r in body["results"]))

    print("[2] 缺号缓冲，等补报")
    status, body = call(
        "POST", "/segments", {"batch_id": "smoke-gap", "segments": [seg("A", 3, 0.3)]}
    )
    check("第 3 段 buffered", body["results"][0]["status"] == "buffered")
    status, missing = call("GET", "/missing/A")
    check("缺号显示 [2]", missing["missing_seqs"] == [2], missing)
    status, preds = call("GET", "/predictions/A")
    check("缓冲段不产生预测", [p["base_seq"] for p in preds] == [1])

    print("[3] 补报第 2 段，连续续算")
    status, body = call(
        "POST", "/segments", {"batch_id": "smoke-backfill", "segments": [seg("A", 2, 0.2)]}
    )
    check("补报 applied", body["results"][0]["status"] == "applied")
    status, preds = call("GET", "/predictions/A")
    check("续算后预测为 1,2,3", [p["base_seq"] for p in preds] == [1, 2, 3], preds)
    preds_before_correction = preds

    print("[4] 迟到旧批次不能复活/覆盖")
    status, body = call(
        "POST", "/segments", {"batch_id": "late-dup", "segments": [seg("A", 2, 0.2)]}
    )
    check("重复批次 duplicate", body["results"][0]["status"] == "duplicate")
    status, body = call(
        "POST", "/segments", {"batch_id": "late-diff", "segments": [seg("A", 2, 0.99)]}
    )
    check("同序号异内容 stale", body["results"][0]["status"] == "stale")
    status, preds = call("GET", "/predictions/A")
    check("预测与迟到前完全一致", preds == preds_before_correction)

    print("[5] 推理中更正，旧预测停供，按新读数续算")
    status, body = call(
        "POST",
        "/corrections",
        {"pump_id": "A", "seq": 2, "readings": [0.8, 0.8, 0.8, 0.8]},
    )
    check("更正受理", status == 200 and body["status"] == "corrected", body)
    check("旧预测 2,3 停供", body["invalidated_base_seqs"] == [2, 3], body)
    check("重算产出 2,3", [p["base_seq"] for p in body["new_predictions"]] == [2, 3])
    status, preds_after = call("GET", "/predictions/A")
    check("查询接口只剩有效预测", [p["base_seq"] for p in preds_after] == [1, 2, 3])
    check("更正段之前的预测保留", preds_after[0]["amplitude"] == preds_before_correction[0]["amplitude"])
    check("更正段起预测已变化", preds_after[1]["amplitude"] != preds_before_correction[1]["amplitude"])

    print("[6] 更正后再到的旧批次仍然失效；同批其他泵不受影响")
    status, body = call(
        "POST", "/segments", {"batch_id": "late-after", "segments": [seg("A", 2, 0.2), seg("B", 2, 0.7)]}
    )
    check("A 旧数据 stale / B 正常 applied",
          [r["status"] for r in body["results"]] == ["stale", "applied"], body)
    status, preds_a = call("GET", "/predictions/A")
    check("A 预测未被旧批次复活", preds_a == preds_after)
    status, preds_b = call("GET", "/predictions/B")
    check("B 的预测照常发布", [p["base_seq"] for p in preds_b] == [1, 2], preds_b)

    print("[7] 整组查询：多泵同一目标段一次返回")
    status, body = call(
        "POST", "/segments", {"batch_id": "smoke-group-ready",
                              "segments": [seg("R1", 1, 0.11), seg("R2", 1, 0.22)]}
    )
    check("整组前两台泵均 applied", all(r["status"] == "applied" for r in body["results"]))
    status, body = group(["R1", "R2"], 2, 0.0)
    check("齐备时整组返回", status == 200 and body["complete"] is True and body["missing_pump_ids"] == [], body)
    check("整组两条且目标段一致", [x["pump_id"] for x in body["predictions"]] == ["R1", "R2"]
          and all(x["prediction"]["target_seq"] == 2 for x in body["predictions"]))
    _, p1 = call("GET", "/predictions/R1")
    check("整组值等于单泵有效预测", body["predictions"][0]["prediction"]["amplitude"] == p1[0]["amplitude"])

    print("[8] 超时：到期只列缺预测的泵")
    status, body = call(
        "POST",
        "/segments",
        {
            "batch_id": "smoke-group-gap",
            "segments": [seg("R1", 2, 0.12), seg("R3", 1, 0.33)],
        },
    )
    check("R1 推进到第 2 段、R3 只有第 1 段",
          [r["status"] for r in body["results"]] == ["applied", "applied"], body)
    started = time.monotonic()
    status, body = group(["R1", "R3", "R9"], 3, 0.4)
    elapsed = time.monotonic() - started
    check("到期 complete=false", status == 200 and body["complete"] is False, body)
    check("到期只列缺预测的泵", body["missing_pump_ids"] == ["R3", "R9"], body)
    check("到期返回空整组", body["predictions"] == [])
    check("确实等到期才返回", 0.35 <= elapsed < 3.0, elapsed)
    check("R1 目标段 3 已齐、不误报缺失", "R1" not in body["missing_pump_ids"])

    print("[9] 等待中补齐缺号：一次唤醒整组返回")
    # R4、R5：R4 已到第 2 段，R5 只到第 1 段。查询等 R5 的目标段 3，
    # 等待期间补报 R5 第 2 段（缺号补齐路径）。
    call("POST", "/segments", {"batch_id": "smoke-w-ready",
                               "segments": [seg("R4", 1, 0.14), seg("R4", 2, 0.24), seg("R5", 1, 0.15)]})
    started = time.monotonic()
    joiner = later(0.2, lambda: call("POST", "/segments",
                                     {"batch_id": "smoke-w-backfill", "segments": [seg("R5", 2, 0.25)]}))
    status, body = group(["R4", "R5"], 3, 5.0)
    joiner.join(timeout=2)
    check("等待被补齐唤醒并整组返回", status == 200 and body["complete"] is True, body)
    check("整组按请求顺序", [x["pump_id"] for x in body["predictions"]] == ["R4", "R5"])
    check("唤醒快于最长等待", time.monotonic() - started < 3.0)
    _, p5 = call("GET", "/predictions/R5")
    check("整组值取补齐后有效预测",
          body["predictions"][1]["prediction"]["amplitude"] == p5[1]["amplitude"])

    print("[10] 等待中更正：整组取更正后的有效值")
    call("POST", "/segments", {"batch_id": "smoke-c-ready",
                               "segments": [seg("R6", 1, 0.16), seg("R6", 2, 0.26), seg("R7", 1, 0.17)]})
    _, before = group(["R6", "R7"], 3, 0.0)
    check("更正前不齐", before["complete"] is False and before["missing_pump_ids"] == ["R7"])
    _, old_p6 = call("GET", "/predictions/R6")

    def correct_then_join() -> None:
        time.sleep(0.2)
        call("POST", "/corrections",
             {"pump_id": "R6", "seq": 1, "readings": [0.96, 0.96, 0.96, 0.96]})
        time.sleep(0.1)
        call("POST", "/segments", {"batch_id": "smoke-c-join", "segments": [seg("R7", 2, 0.27)]})

    starter = later(0.0, correct_then_join)
    status, body = group(["R6", "R7"], 3, 5.0)
    starter.join(timeout=3)
    check("等待中更正后仍整组返回", status == 200 and body["complete"] is True, body)
    check("R6 整组值为更正后的新值",
          body["predictions"][0]["prediction"]["amplitude"] != old_p6[1]["amplitude"], body)
    _, new_p6 = call("GET", "/predictions/R6")
    check("与更正后单泵有效预测一致",
          body["predictions"][0]["prediction"]["amplitude"] == new_p6[1]["amplitude"])

    print("[11] 参数校验")
    for bad in (
        {"pump_ids": [], "target_seq": 2, "max_wait_seconds": 1},
        {"pump_ids": ["R1"], "target_seq": 1, "max_wait_seconds": 1},
        {"pump_ids": ["R1"], "target_seq": 2, "max_wait_seconds": 999},
    ):
        status, _ = call("POST", "/predictions/group-query", bad)
        check(f"非法请求 422: {bad}", status == 422)

    print(f"\n全部通过：{PASS} 项断言")


if __name__ == "__main__":
    main()
