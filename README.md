# 二手车智能评估与相似车推荐

## 展示界面

五页界面采用 AutoScope 视觉主题，包含交互式市场图表、车源卡片、车辆属性档案、估价结果面板与推荐差异表。推荐页加载 `outputs/recommendation_model.pkl`，与 Notebook 保存的标准化和检索口径一致。原界面备份为 `app_before_redesign.py`。

修改 `.streamlit/config.toml` 后，请重启 Streamlit 以应用主题。可运行 `python -m src.verify_app` 检查筛选、估价和推荐；运行 `python -m src.verify_database_actions` 验证页面收藏、浏览写入和重复建库后的记录保留（结束后清理测试记录）。浏览器预览保存在 `outputs/preview_*.png`。截图脚本为可选开发工具，需另装 Playwright 和本机 Edge，并先在 8512 端口启动应用。

数据仅供课程教学演示。原始 `data/vehicles.csv` 保持只读，来源和字段说明见 `data/readme.txt`。

## 本地运行

优先打开根目录 `统一运行.ipynb`，依次执行即可。它会优先使用项目 `.venv`，不依赖旧 `Untitled.ipynb` 中的变量或补丁单元格。

本机已配置的命令行方式：

```powershell
.\.venv\Scripts\python.exe -u run_project.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

完整入口顺序执行：治理/目标尺度CV/180次网格/五模型/六组消融 → EDA → 分价位和缺失误差 → SHAP与10次置换 → 推荐持久化 → SQLite → 页面和数据库回调测试 → 报告与记录。每次先备份现有 `outputs` 到 `runs/<UTC时间>/previous_outputs`。日志、环境、输入哈希和各步骤退出状态写入同一运行目录；最终清单见 `outputs/latest_run.json`。

新电脑建议用 Python 3.12 创建独立环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -u run_project.py
```

本机 `.venv` 借用了 Anaconda 已有科学计算依赖，并在项目内覆盖安装兼容的 SHAP 0.49.1、numexpr 和 bottleneck；不会修改全局环境。`requirements.txt` 是实际运行的项目直接依赖与关键数值依赖，不是整台电脑 `pip freeze`。每轮实际环境另存 `requirements.lock.txt`。新电脑尚未执行独立安装验证。

已有模型只想重建分析和报告可用 `run_project.py --skip-training`；日志明确标记跳过训练，此方式不算完整训练复现。不要在两个 Notebook 或终端同时训练并写同一 `outputs`。

## 报告与实验记录

- `report/课程设计报告_实验结果整理稿.docx`：基于原模板样式与实际 CSV/JSON 整理的技术结果待审阅稿；另附 Markdown 便于修改。
- `report/核心代码附录.docx`：完整核心源码清单。
- `EXPERIMENT_RECORD.md`、`outputs/experiment_summary.json`：本轮指标和验证摘要。
- `AI_LOG.md`：按真实会话阶段登记 AI 协助与已知人工反馈；人工修改、比例和时间戳证据待本人补充。

报告不是署名终稿。姓名学号、独立摘要、个人业务理解、贡献与组员差异、致谢和签字均待本人填写。参考文献已按用户提供的已核实清单整理为14篇中文与7篇英文，并按正文首次出现顺序编号；新增英文条目为 Bukvić 等（DOI:10.3390/su142417034），已核对 Crossref 元数据。中文条目保留原始文献类型：9篇期刊、2篇学位论文、3部专著。如按课程“中文期刊不少于13篇”的严格口径，仍需另补4篇中文期刊。详情见 report/citation_verification.json 与 references.csv。测试集曾在交互开发中多次查看，不宣称是全程未触碰的外部验证。

`src.train_model` 会生成 `outputs/governance_cars.csv`（同时另存为 `outputs/clean_cars.csv`）、数据审计表、训练集交叉验证与网格搜索结果、模型、测试集指标、残差图和置换重要性。建模人群按业务规则排除 `price=1` 和 `price>=999999`，其余缺失值在交叉验证各训练折内填补。测试集只用于最终报告。

`src.make_figures` 生成 8 张探索图；`src.explain_model` 使用 TreeExplainer 输出 SHAP 全局和单车解释；`src.build_database` 建立 SQLite 车辆、收藏、浏览表与 FTS5 检索。

现有 `data/clean_cars.csv` 是课程提供的历史处理产物，不用于模型评估，因为其缺失值已在全量数据上填补。

## 数据限制

- `manufacturer` 与 `model` 是教学化随机配对，不能据此作品牌—车型层面的优劣结论。
- `price` 存在大量集中取值，预测结果只解释挂牌样本中的模式。
- `region` 覆盖有限，结论不代表完整美国市场。
- 价格预测关联不构成因果解释，也不等于真实成交价。

运行结果都落在 `outputs/`，请以实际结果填写报告，不要手工编造指标或贡献记录。
