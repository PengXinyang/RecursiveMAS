# BUAA 单张 V100 无人值守队列

`scripts/watch_buaa_job.py` 是本机后台程序，不是 Codex 云端定时任务。
本机须保持开机、网络及 EasyConnect 在线。程序运行期间请求 Windows
保持唤醒，允许显示器关闭；退出时自动释放该请求，不修改系统电源计划。

程序每 1800 秒刷新指定作业的页面。分配完成后，从该页面提取 SSH 地址，
首次连接固定主机公钥，校验远端 hostname 属于指定作业，再启动独立的远端队列。
网络错误每 5 分钟重试；启动阶段每分钟确认，之后恢复半小时检查。
远端队列不依赖 SSH 长连接，测试成功后立即执行下一条，减少 GPU 空闲。

远端依次执行 `source "$HOME/.zshrc"`、`conda activate recursivemas`，
定位已有 `RecursiveMAS` 项目。使用本次提交的源码快照，不覆盖服务器上已有的
源代码；模型和数据复用项目的 `local_assets` 或已有 `RECURSIVEMAS_ASSETS_DIR`。
缺少的 Sequential-Light 模型和 MATH500 数据在队列开始时一次性准备。
环境缺失、项目不存在、下载失败、测试错误均记录状态并停止，不自动改变实验条件。
若 GPU 已有计算进程则等待，不结束已有任务。

测试保持 `use_cache=False`，FP16、batch=1、单卡、greedy、seed=42，输出上限 1000：

1. Canary：MATH500 两题，latent，R=1，m=8。
2. R 扫描：每配置十题，R=1/2/3，m=32，每个 R 配对 text/latent，共六配置。
3. m 扫描：每配置二十题，R=3，m=8/16/32/64，四个 latent 配置加一个 text 配置。
4. 每组扫描结束自动生成 `summary.csv`。

首轮完成后，`plan=validation` 可追加独立的验证队列：MATH500 每配置 100 题，
R=1/2/3、m=32 的六个 text/latent 配对配置，加上 R=3、m=16；MedQA 完整
四选项测试集抽取 100 题，R=1/3、m=32 的四个配对配置，共 11 个推理配置。
同一数据集各配置都使用 sample_seed=42、batch=1、greedy、输出上限 1000。
MedQA 在该阶段开始前准备完整版本，保留原有 MATH500 和模型资产。
`run_id`（字母、数字、下划线或短横线）为追加运行创建独立控制目录和结果目录，
不覆盖首轮状态。先执行 m=16 的新配置，再执行完整的配对扫描。
此计划属于开销验证，不因 100 题的准确率估计而认定某个配置优于另一配置。

结果位于服务器项目的
`experiments/cost/results/auto_<job-id>/`。
远端控制文件位于 `$HOME/.cache/recursivemas-watch/<job-id>/`。
本地 `state_dir/watch-state.json` 保存最后状态和下一次检查时间，
`remote-state.json`、`remote-bootstrap.log` 是远端状态/启动日志的本地副本。
锁和已启动标记防止重复执行。失败或中途退出的步骤不盲目重跑。

凭据由 `scripts/Save-BuaaWatchCredential.ps1` 交互输入，以 Windows 当前用户的
DPAPI 加密并限制文件 ACL，存入忽略的 `.cache`，不会加入 Git。
隔离 Edge 通过 EasyConnect 直接访问校园页面；Git 推送使用 Clash 7890。
页面/SSH 密码不写入参数、日志或仓库。

本机启动示例（配置里的路径均为绝对路径）：

```powershell
python scripts/watch_buaa_job.py --config .cache/portal_access/job-<id>/config.json
```

配置字段：`job`, `user`, `url`, `pwsh`, `edge`, `profile`, `portal_script`,
`credential_file`, `state_dir`, `python_packages`, `snapshot`, `revision`,
`interval_seconds`，以及可选的 `plan`、`run_id`。`python_packages` 指向安装 asyncssh 及其依赖的目录；
`snapshot` 是 `git archive --format=tar HEAD` 生成的源码包。
启动前可用 `--once` 验证页面检查；`python scripts/test_buaa_watch.py` 验证
队列顺序、失败停止与重复启动保护，无需 GPU。

这是正常实验队列，不能保证平台一定分配 GPU，也不能保证网络、下载或环境故障时
仍可在平台的两小时限期内开始推理；不会通过空转任务绕过资源回收规则。
