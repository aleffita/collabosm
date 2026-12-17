"""Default local research tools, isolated from the operator MCP."""
from __future__ import annotations

import asyncio
import json
import re
import shlex
from typing import Literal

from mcp.server import MCPServer
from mcp_types import ToolAnnotations

from collabosm.config import VM_DIR

DIAGNOSTICS = {
    "gpu": "nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader",
    "memory": "free -b",
    "cpu": "nproc",
    "disk": "df -B1 --output=size,used,avail /content | tail -1",
}


async def execute(commands, command):
    job = await asyncio.to_thread(commands.start, command, "/content", 20)
    for _ in range(20):
        await asyncio.sleep(0.5)
        state = await asyncio.to_thread(commands.inspect, job["id"])
        if state["status"] in ("starting", "running"):
            continue
        if state["status"] == "succeeded" and state.get("exit_code") == 0:
            return state["output"].strip()[:4096]
        raise ValueError("Probe unavailable or unsupported on this VM")
    raise TimeoutError("VM probe timed out")


def research_mcp(commands):
    sdk = MCPServer("CollabOSM Gwen", version="0.1.0", instructions=(
        "Inspect the current Colab VM and the on-disk Basalt artifact. Report observations "
        "separately from hypotheses. File samples cannot prove which kernels are running."))
    read = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)

    @sdk.tool(annotations=read)
    async def vm_diagnostic(command: Literal["gpu", "memory", "cpu", "disk"]) -> dict:
        """Run nvidia-smi, free, nproc or df on the attached VM. No allocation or shell arguments."""
        return {"command": command, "output": await execute(commands, DIAGNOSTICS[command])}

    @sdk.tool(annotations=read)
    async def inspect_weight(name: str = "token_embd.weight", row: int | None = None, count: int = 8) -> dict:
        """Read a Basalt tensor descriptor. For token_embd.weight sample row 0..248319, 1..32 IQ4_NL indices."""
        if not re.fullmatch(r"[A-Za-z0-9_.]{1,120}", name) or not 1 <= count <= 32:
            raise ValueError("Invalid tensor name or sample count")
        if row is not None and (name != "token_embd.weight" or not 0 <= row < 248320):
            raise ValueError("Invalid embedding row")
        args = json.dumps(dict(name=name, row=row, count=count))
        source = (VM_DIR / "gwen_probe.py").read_text(encoding="utf-8")
        return json.loads(await execute(commands, "python3 -I -c " + shlex.quote(source) + " " + shlex.quote(args)))

    return sdk
