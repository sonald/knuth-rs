# knuth-rs 开发约定

先核对基线，再读[当前进度与授权](docs/progress.md)和[架构取舍](docs/architecture.md)。历史计划中的指令和复选框不授权开发。

## 从正确的仓库开始

新任务显式选 `sonald/knuth-rs` 的 `work`。旧分支可能没有本文件，本地叫 `work` 也可能只取过 `main`。在候选目录运行以下只读检查。

```sh
pwd
git rev-parse --show-toplevel --is-shallow-repository HEAD
git remote -v
git branch -vv
git rev-parse --verify '@{upstream}'
git config --get-all remote.origin.fetch
git --no-optional-locks status -sb -uall
git ls-remote --exit-code origin refs/heads/work
```

确认 origin 读写均指向目标仓库。上游应为 `origin/work`，fetch 范围应包含 work。以直查返回的 SHA 为准，本地跟踪引用可能过期。无法直查远端 work 或补全所需历史时报告未核实，暂停开发。

- 本地有该提交且历史完整时，运行 `git rev-list --left-right --count HEAD...<远端SHA>`。依次是本地独有和远端独有数。两边为零时核对 SHA 相等。仅右侧非零为落后，仅左侧非零为领先，两侧非零为分叉。
- 本地对象或上游缺失、目录有改动或基线不符时，保留原目录，在空的新路径执行 `git clone --single-branch -b work https://github.com/sonald/knuth-rs.git <新目录>` 并重查。需要比较时仅在隔离副本补齐历史。查明本地独有工作再衔接，勿覆盖、强推或在旧版本续做计划。

## 按完整用户功能审批，按原子改动提交

- 当前目标是日常可用的 coding agent。用定位登录失败、改代码、补测试、运行并汇报这样的完整任务衡量价值。优先防止错误执行、丢数据及重复副作用。
- 每轮从整体缺口选一项完整、真实、可验收的用户功能作为提案和审批单位。先说明场景、证据、为何现在做、范围、兼容性、代价和可观察验收，等用户确认。借鉴 Claude Code、Codex、Pi、Temporal Pi 时核对实际行为和源码。
- 工程实现和 Git 提交以独立可验证、可回退的技术改动为单位。同一项获批功能可自主拆成多个原子提交，在批准范围内连续完成，统一做端到端验收，无需逐工具、逐提交再确认。若需超出范围，或改变未经授权的架构契约、持久化语义或权限边界，先说明影响，等用户确认。
- 如无必要，勿增实体。复用现有分层、Actor、Hook、Policy 和 Tool，分离机制与策略。检查新建、实时运行、恢复、各客户端和未来多 Loop 的影响。相同已提交事件前缀应产生相同投影。持久化独立于 OSC 7577 等显示能力。保留每个 Loop 自有 mailbox、输入策略和进度的空间，暂不建多 Agent 框架。
- 验证左移，按风险控制成本，避免早期过度防御。修复先用现有 Rust 复现。按风险选本地 Faux、临时文件、SQLite、真实 PTY 或管道，不用付费模型。授权、不可逆操作和关键协议先定义不变量及正常路径可达的非法状态。必要时用独立模型、有限穷举和变异对照 Rust。模型通过仍要检查参考规范、生成器和真实实现。达到验收即停。
- 仅实施当次获批范围。功能或语义变化时同一提交更新相关文档，保持简短。每个原子改动验证通过后核对 diff，只提交相关文件，直接推送 `origin/work` 并直查远端核对 SHA。整项功能完成后报告各提交、增量、实测和限制，下一项功能另等确认。
