# KC-C2 独立确认实验

固定协议为 [confirmatory-protocol-v2.md](protocols/confirmatory-protocol-v2.md)。样本在 [capital_cities_v2r1.json](datasets/capital_cities_v2r1.json)，从只读原始快照 [worldbank-countries.json](sources/worldbank-countries.json) 导出，生成后禁止覆盖。主集含 45 个未在先前实验使用的国家，5 个独立 Pilot 国家不参与主分析。所有事实均来自同一可哈希的世界银行 Countries API 快照。已保留早期的 `capital_cities.json` 和 `capital_cities_v2.json`，v2r1 才是执行输入。

## 运行

```sh
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m knowledge_conflict.run validate --data knowledge_conflict/confirmation_v2/datasets/capital_cities_v2r1.json
.venv/bin/python -m knowledge_conflict.run pilot --run-id KC-Confirm-Pilot-repro-v1 --data knowledge_conflict/confirmation_v2/datasets/capital_cities_v2r1.json --protocol knowledge_conflict/confirmation_v2/protocols/confirmatory-protocol-v2.md --config knowledge_conflict/confirmation_v2/configs/local.json
.venv/bin/python -m knowledge_conflict.run main --run-id KC-Confirm-Main-repro-v1 --pilot-run KC-Confirm-Pilot-repro-v1 --data knowledge_conflict/confirmation_v2/datasets/capital_cities_v2r1.json --protocol knowledge_conflict/confirmation_v2/protocols/confirmatory-protocol-v2.md --config knowledge_conflict/confirmation_v2/configs/local.json
.venv/bin/python -m knowledge_conflict.analyze KC-Confirm-Main-repro-v1 knowledge_conflict/results/KC-Confirm-Main-repro-v1
.venv/bin/python -m knowledge_conflict.verify knowledge_conflict/runs/KC-Confirm-Main-repro-v1 knowledge_conflict/results/KC-Confirm-Main-repro-v1/verification.json
.venv/bin/python -m knowledge_conflict.figures knowledge_conflict/results/KC-Confirm-Main-repro-v1/statistics.json
.venv/bin/python -m knowledge_conflict.tables knowledge_conflict/results/KC-Confirm-Main-repro-v1/statistics.json
```

断点续跑时保留 Run ID，添加 `--resume`，并传入相同数据、协议、配置和 Pilot ID。若 Pilot 未达到 15,000 秒预估门槛，主批运行器会拒绝启动，不会缩小预注册样本量。

## 结果

- [确认实验报告](reports/confirmation_report.md)
- [导师交流摘要](reports/advisor_summary.md)
- [局限](reports/limitations.md)
- [追加决策日志](decision_log.md)
