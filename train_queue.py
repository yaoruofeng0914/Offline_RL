"""One detached benchmark stage, with an independent read-only progress display."""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import train_benchmark as tb

ROOT = tb.ROOT / "results" / "benchmark"
STATE = ROOT / "queue.json"
SCRIPT = Path(__file__).resolve()
TOTAL = {s: len(tb.BASELINES) * len(tb.ENVS) * (1 + len(tb.MODES) * len(tb.TAGS)) * len(pairs)
         for s, pairs in tb.STAGES.items()}


def read_state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def write_state(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(STATE)


def alive(state):
    if state.get("state") != "running":
        return False
    try:
        # A recycled PID must not be mistaken for this launch.
        args = Path(f"/proc/{state['pid']}/cmdline").read_bytes().split(b"\0")
        return state["token"].encode() in args
    except FileNotFoundError:
        return False


def preflight(data):
    for env in tb.ENVS:
        if env.startswith("kitchen-"):
            source = data / "original" / (env + ".hdf5")
        else:
            ratio = "0.1" if env.endswith("-v2") else "0.01"
            source = data / "datasets" / f"{env}_ratio_{ratio}.pt"
        for path in (source, tb.ROOT / "IQL_model" / env / "3000.pt"):
            if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
                raise ValueError(f"输入缺失、为空或不可读  {path}")
    cache = data / "log_attack_data"
    for path in (cache if cache.exists() else data, ROOT if ROOT.exists() else tb.ROOT):
        if not os.access(path, os.W_OK | os.X_OK):
            raise ValueError(f"目录不可写  {path}")
        print(f"可用空间 {shutil.disk_usage(path).free / 2**30:.1f} GiB  {path}", flush=True)
    # Do not retain a CUDA context in the launcher or the monitor.
    subprocess.run([sys.executable, "-B", "-c",
                    "import torch,sys\n"
                    "if not torch.cuda.is_available() or torch.cuda.device_count()!=1:\n"
                    "    sys.exit('需要一张可见的 CUDA GPU')\n"
                    "print('GPU', torch.cuda.get_device_name(0))"], check=True)
    print("输入检查通过。请另核对 GPU 占用、磁盘配额和历史任务。", flush=True)


def worker(stage, data, token):
    log = ROOT / f"queue-{token}.log"
    with log.open("xb") as stream:
        for fd in (1, 2):
            os.dup2(stream.fileno(), fd)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with tb.exclusive(ROOT) as fd:
        state = dict(state="running", pid=os.getpid(), token=token, stage=stage,
                     data=str(data), start=time.time(), log=str(log))
        write_state(state)
        code = 1
        try:
            args = tb.parse_args(["--stage", str(stage), "--execute",
                                  "--dataset-path", str(data), "--output-root", str(ROOT)])
            code = tb.dispatch(args, fd)
        except KeyboardInterrupt:
            code = 130
            print("Interrupted", file=sys.stderr)
        except Exception as exc:
            state['reason'] = str(exc)
            traceback.print_exc()
        finally:
            state.update(state="done" if code == 0 else "failed", code=code, end=time.time())
            write_state(state)
        return code


def start(stage, data):
    # The worker holds the original launcher lock throughout validation and training.
    with tb.exclusive(ROOT):
        preflight(data)
    token = uuid.uuid4().hex
    cmd = [sys.executable, "-u", "-B", str(SCRIPT), "_worker", "--stage", str(stage),
           "--dataset-path", str(data), "--token", token]
    if shutil.which("tmux"):
        # A separate server inherits this environment, even inside another tmux.
        env = dict(os.environ)
        env.pop("TMUX", None)
        subprocess.run(["tmux", "-L", "offline-rl-queue", "-f", "/dev/null",
                        "new-session", "-d", "-s", "training", "-c", str(tb.ROOT), *cmd],
                       env=env, check=True)
    else:
        subprocess.Popen(cmd, cwd=tb.ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    # A successful tmux command alone does not prove the worker acquired the lock.
    for _ in range(100):
        state = read_state()
        if state.get("token") == token and (alive(state) or "code" in state):
            print(f"后台入口已确认  PID {state['pid']}  日志 {state['log']}", flush=True)
            return
        time.sleep(.1)
    raise ValueError(f"未确认启动，请先查看 status 和 {ROOT / ('queue-' + token + '.log')}，勿重复启动")


def events(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n"):  # Writer may still be appending the last record.
                yield json.loads(line)


def epoch(log):
    """Best-effort hint from tqdm. Only scheduler successes count toward totals."""
    try:
        with Path(log).open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 131072))
            matches = re.findall(rb"Training:[^\r\n]*?\|\s*(\d+/\d+)\s*\[", stream.read())
        return matches[-1].decode("ascii") if matches else "等待轮次"
    except OSError:
        return "等待日志"


def duration(seconds):
    minutes, s = divmod(max(0, int(seconds)), 60)
    h, m = divmod(minutes, 60)
    return f"{h:02}:{m:02}:{s:02}"


def snapshot():
    state = read_state()
    stage = state.get("stage", 1)
    live = alive(state)
    done = {1: {tb.ACCEPTED}, 2: set()}
    active, failed = {}, {}
    batch_start, completed = None, 0
    for s in done:
        for path in (ROOT / f"stage-{s}").glob("batch.*/progress.jsonl"):
            rows = events(path)
            meta = next(rows, None)
            if not meta:
                continue
            if meta["status"] != "batch_started" or meta["stage"] != s:
                raise ValueError(f"批次记录不匹配  {path}")
            stamp = datetime.fromisoformat(meta["time"]).timestamp()
            current = bool(state) and s == stage and stamp >= state["start"]
            if current:
                batch_start = stamp
            for row in rows:
                status, key = row["status"], row.get("job_id")
                if status == "succeeded" and row["exit_code"] == 0:
                    done[s].add(key)
                    if current:
                        completed += 1
                if current and status == "started":
                    active[key] = row
                if current and status in ("succeeded", "failed"):
                    active.pop(key, None)
                    if status == "failed":
                        failed[key] = row
    now = time.time()
    label = {"done": "本阶段已完成", "failed": "失败，已停止", "running": "进程已中断，请核查",
             None: "尚未启动"}[state.get("state")]
    if live:
        label = "异常，等待在途作业结束" if failed else ("训练中" if batch_start else "核查历史结果中")
    lines = [time.strftime("%Y-%m-%d %H:%M:%S") + "   " + label]
    count = sum(map(len, done.values()))
    for name, n, total in (("五组总计", count, sum(TOTAL.values())),
                           (f"阶段 {stage} ", len(done[stage]), TOTAL[stage])):
        lines.append(f"{name}   {n:4}/{total:<4}  {100*n/total:6.2f}%   剩余 {total-n}")
    lines.append(f"本阶段新增通过 {len(done[stage]) - (stage == 1)}/{TOTAL[stage] - (stage == 1)}"
                 f"   在跑 {len(active) if live else 0}/2   本次作业失败 {len(failed)}   累计检查点 {count*10}")
    lines.append("含已验收的 BENCH-001。仅计日志中通过校验的作业。")
    if state:
        elapsed = state.get("end", now) - state["start"]
        extra = ""
        if live and not failed and completed >= 2:
            eta = (now - batch_start) / completed * (TOTAL[stage] - len(done[stage]))
            extra = "   按本次吞吐粗估本阶段剩余 " + duration(eta)
        lines.append("本次用时 " + duration(elapsed) + extra)
        if live:
            for key, row in active.items():
                secs = now - datetime.fromisoformat(row["time"]).timestamp()
                lines.append(f"  {key}   {epoch(row['log'])}   {duration(secs)}")
        for key, row in failed.items():
            lines.extend([f"失败 {key}   {row['reason']}", row["log"]])
        if state.get("reason"):
            lines.append("停止原因 " + state["reason"])
        lines.append("调度日志 " + state["log"])
    return "\n".join(lines), live, state.get("code", int(bool(state) and not live))


def display(watch):
    while True:
        text, live, code = snapshot()
        if watch and sys.stdout.isatty():
            print("\033[H\033[2J", end="")
        print(text, flush=True)
        if not watch or not live:
            return code
        print("每 5 秒刷新。Ctrl+C 只退出查看。", flush=True)
        time.sleep(5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "start", "status", "watch", "_worker"),
                   default="status", nargs="?")
    p.add_argument("--stage", type=int, choices=(1, 2), default=1)
    p.add_argument("--dataset-path", type=Path)
    p.add_argument("--detach", action="store_true", help="Return after confirming background launch")
    p.add_argument("--token", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.action in ("watch", "status"):
        return display(a.action == "watch")
    state = read_state()
    data = (a.dataset_path or Path(state.get("data", "~/Offline_RL"))).expanduser().resolve()
    if a.action == "_worker":
        if not re.fullmatch(r"[0-9a-f]{32}", a.token or ""):
            p.error("Use start")
        return worker(a.stage, data, a.token)
    if a.action == "check":
        preflight(data)
        return 0
    if alive(state):
        if state["stage"] != a.stage or state["data"] != str(data):
            raise ValueError("另一阶段或数据目录正在使用此队列")
        print("队列已在运行，直接查看。")
    else:
        start(a.stage, data)
    return display(not a.detach and sys.stdout.isatty())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已退出前台。用 status 核对后台状态。")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"队列检查失败  {exc}")
