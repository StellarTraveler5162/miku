# Validation

- baseline-v2 使用 datasets/pilot.json，最多 12 个新 token，设备为 cpu。
- interventions-v2 使用 datasets/pilot.json，最多 12 个新 token，设备为 cpu。
- baseline-760m-v1 使用 datasets/pilot.json，最多 12 个新 token，设备为 cpu。
- interventions-760m-v1 使用 datasets/pilot.json，最多 12 个新 token，设备为 cpu。
- screen-full-mps-v1 使用 datasets/pilot.json，最多 12 个新 token，设备为 mps。
- 先导设置有 12 个控制题和每题 3 个改写，确认设置有 100 个控制题和每题 10 个改写。
- 快照生成和贪心控制采用各运行清单注明的解码配置。
- 需要人工复核的输出保存在复核队列中。
- No defence arm was executed.
- Processed 8228 unique sample records and 1025 candidate-probability records.
