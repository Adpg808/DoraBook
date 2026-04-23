# dora-book

用于把书单 CSV 筛成更适合作为大学图书馆馆藏的候选结果。

## 输入格式

CSV 需要包含以下列：

- `书名`
- `ISBN`
- `详情页URL`

## 工作流

代码内实现了 4 个 agent：

- `CatalogIngestAgent`
- `MetadataRetrievalAgent`
- `LibraryFitJudgeAgent`
- `ReviewAgent`

默认检索顺序：

1. Google Books ISBN 查询
2. Open Library ISBN 查询
3. 新华书店详情页抓取
4. Tavily 搜索补证（仅在证据不足且配置了 `TAVILY_API_KEY` 时）

默认判定模式为 `hybrid`：

- `hybrid`: 规则优先，LLM 仅处理边界项
- `llm_only`: 全部交给 LLM 判定，规则不参与裁决

命令行默认显示两个阶段的进度条：`Retrieve` 和 `Judge`。如果不需要，可加 `--no-progress`。

并发控制支持拆分：

- `--retrieval-concurrency`: 抓取并发
- `--judge-concurrency`: 判定并发

对于 `llm_only`，通常建议抓取并发保守、判定并发稍高。

## 运行

```bash
python3 -m dora_book run \
  --inputs xhsd_literature_260323_2.csv xhsd_renwen_260323_2.csv \
  --out-dir outputs/run_01 \
  --retrieval-concurrency 6 \
  --judge-concurrency 12
```

只做标题规则预筛，不联网：

```bash
python3 -m dora_book run \
  --inputs xhsd_literature_260323_2.csv xhsd_renwen_260323_2.csv \
  --out-dir outputs/offline \
  --offline
```

## 可选环境变量

- `LLM_API_KEY`
- `LLM_BASE_URL`
- `LLM_MODEL`
- `GOOGLE_BOOKS_API_KEY`
- `TAVILY_API_KEY`
- `DORA_JUDGE_MODE`
- `DORA_LLM_TIMEOUT`
- `DORA_LLM_PARSE_RETRIES`
- `DORA_RETRIEVAL_CONCURRENCY`
- `DORA_JUDGE_CONCURRENCY`
- `DORA_HTTP_TIMEOUT`
- `DORA_PER_HOST_DELAY`

程序会自动读取项目根目录下的 `.env`。

LLM 未配置时，系统会退化为规则判定 + `review` 保守策略。
