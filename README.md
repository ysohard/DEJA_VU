# DEJA_VU

déjà vu 论文的复现代码：基于 EEG / ECG / EMG / GSR 等生理信号的预处理、分段，以及情绪（Ekman / SAM）分析流水线。

## 项目目标

复现论文中从原始 `.xdf` 记录到情绪验证结论的完整链路：信号清洗 → 分段 → 信噪比 / SAM / journey / Ekman 分析 → 主图，并在此基础上扩展动力学（临界慢化 EWS）分析。

## 目录结构

```
README.md     项目目标、运行方式、数据来源
src/          核心代码:config_final.py(集中配置)+ lib_*.py 工具库;src/dynamics/ 动力学工具库
scripts/      编号流水线脚本(05/07/.../31)+ 远程运维脚本(deploy/run/fetch/status/stop)
results/      输出的表格、图片、日志摘要(不入库)
tests/        最小可运行的 smoke 测试
papers/       参考论文 PDF
data/         原始与中间数据(在服务器,本地不存,不入库)
logs/         从服务器拉回的运行日志(不入库)
```

## 运行方式

1. 准备数据：数据根目录下含 `raw/`、`preprocessed/`、`segments/` 以及 `data.xlsx`、`deja_vu_database.db`。
2. 指向数据根目录：`export DEJA_VU_ROOT=/path/to/data_root`（服务器由 `scripts/run.sh` 自动注入）。
3. 按编号顺序运行脚本（脚本自带 `sys.path` 引导，从任意位置都能跑）：

   ```
   python scripts/05_run_preprocessing.py   # 读 .xdf → 清洗 → 存 HDF5
   python scripts/07_run_segmentation.py    # level1 分段
   python scripts/15_run_snr_analysis.py    # 信噪比分析
   python scripts/16_sam_validation.py      # SAM 评分验证
   python scripts/18_journey_analysis.py    # journey 分析
   python scripts/19_create_main_figures.py # 生成主图
   python scripts/26_holistic_ekman.py      # Ekman 情绪整体分析
   python scripts/31_transition_ews.py      # 情绪转移临界慢化(EWS)分析
   ```

   远程执行见 `scripts/`：`deploy.sh`（推代码）/ `run.sh <脚本名>`（tmux 后台跑）/ `status.sh`（看进度）/ `fetch.sh`（拉回 results、logs）。

## 环境

Python 3.13，conda env `dissertation`（见 `environment.yml` / `environment-linux.yml`）。科学栈 numpy / pandas / scipy / scikit-learn / statsmodels；信号处理 MNE / neurokit2 / autoreject / pyxdf；存储 HDF5 / SQLite。

> `requirements.txt` 含 Windows 专属包，macOS/Linux 不能直接 `pip install -r`，请用 conda env 文件。

## 数据来源

déjà vu 实验采集的 EEG / ECG / EMG / GSR 多模态生理信号（`.xdf`）与对应的 SAM / Ekman 主观评分（`data.xlsx`）。数据存放在服务器，不随代码入库。
