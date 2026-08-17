"""Download a ticker's latest 10-K from SEC EDGAR and save as plain text.

Free, legal, official. No API key. Uses only the Python standard library (urllib).

Usage:
    python scripts/download_10k.py --ticker AAPL
    python scripts/download_10k.py --ticker MSFT --out data/msft_10k.txt

Pipeline:
    company_tickers.json  ->  CIK for the ticker
    submissions JSON      ->  latest "10-K" accession + primary-doc name
    primary document      ->  saved, then HTML -> text (best-effort strip)
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path
import html

UA = {"User-Agent": "FundamentLens research lj58@rice.edu"}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def get_cik(ticker: str) -> str:
    data = json.loads(fetch("https://www.sec.gov/files/company_tickers.json"))
    for row in data.values():
        if row["ticker"].upper() == ticker.upper():
            return str(row["cik_str"]).zfill(10)
    raise KeyError(f"ticker {ticker} 不在 company_tickers.json 里")


def latest_10k(cik: str):
    subs = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik}.json"))
    forms = subs["filings"]["recent"]
    for form, acc, doc in zip(forms["form"], forms["accessionNumber"], forms["primaryDocument"]):
        if form == "10-K":
            return acc, doc
    raise LookupError("近两年提交里没找到 10-K")


def html_to_text(html_bytes: bytes) -> str:
    # 极简去标签：够把 10-K 正文抽出来，不用漂亮。
    text = html_bytes.decode("utf-8", errors="replace")
    text = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cik = get_cik(args.ticker)
    acc, doc = latest_10k(cik)
    acc_no_dash = acc.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_no_dash}/{doc}"
    print(f"下载 {args.ticker} 的 10-K: {url}")

    raw = fetch(url)
    text = html_to_text(raw)

    m = re.search(r"part i\b", text, re.IGNORECASE)
    text = text[m.start():]

    out = Path(args.out) if args.out else Path(f"data/{args.ticker.lower()}_10k.txt")
    out.write_text(text, encoding="utf-8")
    print(f"已保存 {len(text)} 字符 -> {out}")


if __name__ == "__main__":
    main()
