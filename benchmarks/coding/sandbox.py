import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DOCKER_IMAGE = "python:3.13-slim"
TIMEOUT_SECONDS = 10
MEMORY_LIMIT = "512m"


@dataclass
class TestResult:
    task_id: str
    passed: bool
    error: str = ""
    output: str = ""
    extra: dict = field(default_factory=dict)


def _build_harness(code: str, tests: list[str], entry_point: str | None) -> str:
    lines = [code, "", ""]
    if entry_point:
        lines.append(f"_entry = {entry_point}")
    for test in tests:
        lines.append(test)
    return "\n".join(lines)


def run_in_docker(script: str, timeout: int = TIMEOUT_SECONDS) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        script_path = Path(tmp) / "solution.py"
        script_path.write_text(script, encoding="utf-8")
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "--memory",
            MEMORY_LIMIT,
            "--cpus",
            "1",
            "-v",
            f"{tmp}:/work:ro",
            "-w",
            "/work",
            DOCKER_IMAGE,
            "python",
            "-I",
            "-S",
            "/work/solution.py",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout}s"
        except FileNotFoundError:
            return False, "docker not available"
        output = (proc.stdout + proc.stderr)[-2000:]
        return proc.returncode == 0, output


def evaluate_task(
    task_id: str,
    prompt: str,
    completion: str,
    tests: list[str],
    entry_point: str | None,
) -> TestResult:
    script = _build_harness(prompt + completion, tests, entry_point)
    passed, output = run_in_docker(script)
    return TestResult(task_id=task_id, passed=passed, output=output)


def summarize(results: list[TestResult], label: str) -> dict[str, float | int | str]:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    return {
        "benchmark": label,
        "total": total,
        "passed": passed,
        "pass@1": round(passed / total, 4) if total else 0.0,
    }
