#!/usr/bin/env python3
"""Multi-GPU parallel evaluator for ReHAM v3 on RoboLab-120."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def _read_episode_record(slot_out: Path) -> dict | None:
    ep_files = sorted(glob.glob(str(slot_out / "**" / "episode_results.jsonl"), recursive=True))
    if not ep_files and (slot_out / "episode_results.jsonl").exists():
        ep_files = [str(slot_out / "episode_results.jsonl")]
    if not ep_files:
        return None
    try:
        lines = [ln for ln in Path(ep_files[0]).read_text().splitlines() if ln.strip()]
        return json.loads(lines[-1]) if lines else None
    except Exception:
        return None


def _format_receipt(task: str, gpu: int, rc: int, wall_s: float, slot_out: Path, log_path: Path, ep_record: dict | None, *, resumed: bool = False) -> dict:
    ep = ep_record or {}
    astra = ep.get("astra") or ep.get("llm") or {}
    return {
        "task": task,
        "gpu": gpu,
        "returncode": rc,
        "resumed": resumed,
        "wall_s": round(wall_s, 2),
        "success": ep.get("success"),
        "score": ep.get("score", ep.get("subtask_score")),
        "status": ep.get("reham_exit_reason", ep.get("policy_status", ep.get("status"))),
        "calls": astra.get("calls", ep.get("model_calls")),
        "input_tokens": astra.get("input_tokens"),
        "output_tokens": astra.get("output_tokens"),
        "total_tokens": astra.get("total_tokens"),
        "slot_out": str(slot_out),
        "log": str(log_path),
    }


def run_task(task: str, gpu: int, out_root: Path, video_mode: str, seed: int, eval_mode: str = "unlimited") -> dict:
    slot_out = out_root / "robolab" / f"{task}_num-runs1_seed{seed}_instruction-typedefault"
    log_path = out_root / "logs" / f"{task}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_episode_record(slot_out)
    if (
        existing is not None
        and "success" in existing
        and existing.get("reham_exit_reason") not in ("model_error", "infrastructure_error")
    ):
        return _format_receipt(task, gpu, 0, 0.0, slot_out, log_path, existing, resumed=True)
    if slot_out.exists():
        shutil.rmtree(slot_out, ignore_errors=True)
    cmd = [
        sys.executable,
        str(ROOT / "run.py"),
        "robolab",
        "--task",
        task,
        "--task-dirs",
        "benchmark",
        "--device",
        "cuda:0",
        f"--kit_args=--/renderer/activeGpu={gpu}",
        "--num-runs",
        "1",
        "--seed",
        str(seed),
        "--headless",
        "--video-mode",
        video_mode,
        "--eval-mode",
        eval_mode,
        "--output-folder-name",
        str(slot_out),
    ]
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(gpu),
        OMNI_KIT_ACCEPT_EULA="YES",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        REHAM_SAM3_CHECKPOINT=str(ROOT / "artifacts/models/sam3.1_multiplex.pt"),
    )
    if not env.get("OPENAI_API_KEY", "").strip():
        env.pop("OPENAI_API_KEY", None)
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
    ep_record = _read_episode_record(slot_out)
    return _format_receipt(task, gpu, proc.returncode, time.time() - t0, slot_out, log_path, ep_record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "suites" / "robolab" / "robolab120.txt")
    parser.add_argument("--gpus", default="0,1,2,3", help="Comma-separated GPU IDs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video-mode", choices=("all", "viewport", "sensor", "none"), default="sensor")
    parser.add_argument("--eval-mode", choices=("unlimited", "self_report"), default="unlimited",
                        help="unlimited (default): env success or budget; self_report: allow agent s=done/block")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tasks = [line.strip() for line in args.suite.read_text().splitlines() if line.strip() and not line.startswith("#")]
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_root = (args.out or (ROOT / "runs" / f"robolab120_seed{args.seed}_{stamp}")).resolve()

    if args.dry_run:
        print(json.dumps({"suite": str(args.suite), "num_tasks": len(tasks), "gpus": gpus, "out_root": str(out_root)}, indent=2))
        return

    out_root.mkdir(parents=True, exist_ok=True)
    queue = list(tasks)
    results = []
    lock = threading.Lock()
    halt = threading.Event()
    consecutive_infra_failures = 0

    def worker(gpu_id: int):
        nonlocal consecutive_infra_failures
        while not halt.is_set():
            with lock:
                if not queue or halt.is_set():
                    return
                task = queue.pop(0)
            print(f"[GPU {gpu_id}] START {task}", flush=True)
            res = run_task(task, gpu_id, out_root, args.video_mode, args.seed, args.eval_mode)
            is_infra_fail = (
                res["returncode"] != 0
                or res.get("status") in ("model_error", "infrastructure_error")
                or res.get("success") is None
            )
            with lock:
                results.append(res)
                done_n = len(results)
                if is_infra_fail:
                    consecutive_infra_failures += 1
                    if consecutive_infra_failures >= 3:
                        halt.set()
                        print(
                            f"[HALT] Stopping queue drain after {consecutive_infra_failures} consecutive "
                            f"model/process errors (likely API quota/auth limit). Resume with same --out.",
                            flush=True,
                        )
                else:
                    consecutive_infra_failures = 0
                (out_root / "run_receipts.partial.json").write_text(
                    json.dumps({"tasks": len(tasks), "completed": done_n, "halted": halt.is_set(), "results": results}, indent=2)
                )
            print(
                f"[GPU {gpu_id}] DONE  {task} rc={res['returncode']} "
                f"success={res.get('success')} score={res.get('score')} "
                f"status={res.get('status')} calls={res.get('calls')} "
                f"({res['wall_s']}s) [{done_n}/{len(tasks)}]",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = [pool.submit(worker, g) for g in gpus]
        for fut in as_completed(futs):
            fut.result()

    summary_file = out_root / "run_receipts.json"
    summary_file.write_text(json.dumps({"tasks": len(tasks), "halted": halt.is_set(), "results": results}, indent=2))
    failed = [
        r["task"]
        for r in results
        if r["returncode"] != 0 or r.get("status") in ("model_error", "infrastructure_error") or r.get("success") is None
    ]
    print(
        f"Completed {len(results)}/{len(tasks)} tasks -> {summary_file} "
        f"(halted={halt.is_set()}, process/model failures: {len(failed)})"
    )
    sys.exit(1 if (failed or len(results) < len(tasks)) else 0)


if __name__ == "__main__":
    main()
