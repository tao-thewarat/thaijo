import sys
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from bs4 import BeautifulSoup
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

from cache import get_summary, save_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("thaijo-api")

client_openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

thai_jo_api_client: Optional[httpx.AsyncClient] = None
html_client: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global thai_jo_api_client, html_client
    api_timeout = httpx.Timeout(connect=20.0, read=60.0, write=20.0, pool=20.0)
    html_timeout = httpx.Timeout(connect=20.0, read=60.0, write=20.0, pool=20.0)

    thai_jo_api_client = httpx.AsyncClient(
        base_url="https://www.tci-thaijo.org/api",
        timeout=api_timeout,
        follow_redirects=True,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; thaijo-api/1.0)",
            "Accept": "application/json,text/plain,*/*",
        },
    )

    html_client = httpx.AsyncClient(
        timeout=html_timeout,
        follow_redirects=True,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; thaijo-api/1.0)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )

    logger.info("HTTP clients initialized")
    try:
        yield
    finally:
        if thai_jo_api_client:
            await thai_jo_api_client.aclose()
        if html_client:
            await html_client.aclose()
        logger.info("HTTP clients closed")


app = FastAPI(lifespan=lifespan)

class SearchPayload(BaseModel):
    term: str
    page: int = 1
    size: int = 10
    strict: bool = True
    title: bool = True
    author: bool = True
    abstract: bool = True


async def fetch_with_retry(
    client: httpx.AsyncClient,
    url: str,
    retries: int = 3,
    backoff_base: float = 0.8,
) -> httpx.Response:
    last_err: Exception | None = None
    for i in range(retries):
        try:
            r = await client.get(url)
            r.raise_for_status()
            return r
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last_err = e
            wait = backoff_base * (2**i)
            logger.warning("Retry %s/%s url=%s err=%s wait=%.1fs", i + 1, retries, url, repr(e), wait)
            await asyncio.sleep(wait)
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if 400 <= status < 500:
                logger.warning("HTTP %s (no-retry) url=%s", status, url)
                raise
            last_err = e
            wait = backoff_base * (2**i)
            logger.warning("HTTP %s retry %s/%s url=%s wait=%.1fs", status, i + 1, retries, url, wait)
            await asyncio.sleep(wait)

    assert last_err is not None
    raise last_err


def extract_citation(soup: BeautifulSoup) -> str | None:
    citation_div = soup.find("div", id="citationOutput")
    if not citation_div:
        return None
    citation_text_div = citation_div.find("div", class_="csl-right-inline")
    if not citation_text_div:
        return None
    return citation_text_div.get_text(strip=True)


def summarize_pdf_link(pdf_url: str, term: str) -> str:
    cached = get_summary(pdf_url)
    if cached:
        return cached

    prompt = f"""
คุณเป็นอาจารย์{term}และนักวิจัย

มีบทความวิชาการทาง{term}อยู่ที่ลิงก์ต่อไปนี้:
{pdf_url}

กรุณาสรุปเนื้อหาของบทความนี้เป็นภาษาไทย
ความยาวประมาณ 3 หน้ากระดาษ A4
ใช้สำนวนเชิงวิชาการ

โครงสร้าง:
1. บทนำและความสำคัญของหัวข้อ
2. ความสัมพันธ์ทางคลินิก/เชิงวิชาการ
3. แนวคิด ผลการศึกษา และข้อค้นพบสำคัญ
4. ผลกระทบต่อการดูแลรักษาหรือการประยุกต์ใช้
5. สรุปภาพรวม

หากรายละเอียดเชิงตัวเลขไม่ครบ ให้สรุปเชิงแนวคิดตามหลักวิชาการ
"""

    response = client_openai.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {"role": "system", "content": term},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )

    summary = response.choices[0].message.content or ""
    save_summary(pdf_url, summary)
    return summary


@app.post("/api/v1/thaijo")
async def thaijo_search(msg: SearchPayload):
    assert thai_jo_api_client is not None
    assert html_client is not None

    logger.info("Search request: %s", msg.model_dump())

    resp = await thai_jo_api_client.post("/articles/search/", json=msg.model_dump())
    resp.raise_for_status()

    response_data = resp.json()
    raw_results = response_data.get("result", [])
    logger.info("Search response count=%s", len(raw_results))

    results = []
    for idx, result in enumerate(raw_results, start=1):
        article_url = result.get("articleUrl")
        if not article_url:
            continue

        logger.info("(%s/%s) Fetch article: %s", idx, len(raw_results), article_url)

        try:
            content = await fetch_with_retry(html_client, article_url, retries=3)
        except httpx.TimeoutException as e:
            logger.warning("Timeout fetching article_url=%s err=%s", article_url, repr(e))
            continue
        except httpx.HTTPError as e:
            logger.warning("HTTP error fetching article_url=%s err=%s", article_url, repr(e))
            continue
        except Exception as e:
            logger.exception("Unexpected error fetching article_url=%s err=%s", article_url, repr(e))
            continue

        soup = BeautifulSoup(content.text, "html.parser")

        pdf_link = soup.find("a", class_="obj_galley_link pdf")
        if not pdf_link:
            logger.warning("No PDF link found for %s", article_url)
            continue

        pdf_url = pdf_link.get("href")
        if not pdf_url:
            logger.warning("PDF link has no href for %s", article_url)
            continue

        logger.info("Found PDF: %s", pdf_url)

        citation = extract_citation(soup)
        try:
            summary = summarize_pdf_link(pdf_url, msg.term)
        except Exception as e:
            logger.exception("Summarize failed pdf_url=%s err=%s", pdf_url, repr(e))
            continue

        results.append(
            {
                "pdf_url": pdf_url,
                "summary": summary,
                "reference": citation,
            }
        )

    return {"count": len(results), "results": results}
