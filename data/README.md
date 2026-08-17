# data/

放财报文本（`.txt` / `.md`）。`LocalTextLoader` 会读这个目录里的所有文本文件建索引。

- `sample_10k_apple.txt` 是占位样例（**不含任何真实财务数据**），只用来跑通冒烟测试。
- 真实数据用 `python scripts/download_10k.py --ticker AAPL` 下载（SEC EDGAR，免费、合法）。
- 下载下来的 `.txt` 被 `.gitignore` 排除，不会提交进仓库。

目标语料：20–30 家美股公司的最近 10-K（年报到正文几万字，百万 token 级）。
