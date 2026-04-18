# tools/audit

这里放 **repo-owned audit / boundary / progress inspection** CLIs。

职责：
- 审计 canonical500 matrix / live curves
- 检查 substrate boundary
- 提取训练进度等 benchmark-core inspection

不放：
- workspace queue ownership audit
- host-level deploy / refresh glue

- `audit_vlm_suite_remote_handoff.py` / `audit_agent_suite_remote_handoff.py`：把 suite runbook 里的远端接管步骤收成可执行 handoff payload，显式列出 local sync roots、remote commands、ready-to-run blocker 与建议的 rsync 命令。
