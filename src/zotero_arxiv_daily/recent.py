"""Manual seven-day RAG digest. The scheduled RSS workflow is unchanged."""
from datetime import datetime, timedelta, timezone
from html import escape
import re
import xml.etree.ElementTree as ET

import hydra
import requests
from loguru import logger
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from zotero_arxiv_daily.construct_email import render_email
from zotero_arxiv_daily.executor import Executor
from zotero_arxiv_daily.protocol import Paper
from zotero_arxiv_daily.reranker.base import BaseReranker
from zotero_arxiv_daily.utils import send_email


class LexicalFallback(BaseReranker):
    def get_similarity_score(self, s1, s2):
        from sklearn.feature_extraction.text import TfidfVectorizer

        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 sublinear_tf=True).fit_transform(s1 + s2)
        return (matrix[:len(s1)] @ matrix[len(s1):].T).toarray()


def retrieve(categories, start, end):
    cats = " OR ".join(f"cat:{c}" for c in categories)
    query = (f'({cats}) AND (all:"retrieval augmented" OR all:"retrieval-augmented" '
             f'OR all:RAG) AND submittedDate:[{start} TO {end}]')
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=4, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get("https://export.arxiv.org/api/query",
                               params=dict(search_query=query, start=0, max_results=100,
                                           sortBy="submittedDate", sortOrder="descending"),
                               timeout=(10, 45))
        response.raise_for_status()
    papers = {}
    for entry in ET.fromstring(response.content).findall("{*}entry"):
        key = entry.findtext("{*}id", "").split("/")[-1].split("v")[0]
        if not re.fullmatch(r"\d{4}\.\d{4,5}", key):
            continue
        title = " ".join(entry.findtext("{*}title", "").split())
        abstract = " ".join(entry.findtext("{*}summary", "").split())
        if title and abstract:
            papers[key] = Paper("arxiv", title,
                                [a.text for a in entry.findall("{*}author/{*}name")],
                                abstract, f"https://arxiv.org/abs/{key}",
                                f"https://arxiv.org/pdf/{key}")
    return list(papers.values())


@hydra.main(version_base=None, config_path="../../config", config_name="default")
def main(config):
    executor = Executor(config)
    corpus = executor.filter_corpus(executor.fetch_zotero_corpus())
    if not corpus or config.email.receiver != config.email.sender:
        raise RuntimeError("The digest requires a populated library and self-delivery.")
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=7)
    candidates = retrieve(config.source.arxiv.category, start.strftime("%Y%m%d%H%M"),
                          end.strftime("%Y%m%d%H%M"))
    known = {p.title.casefold() for p in corpus}
    candidates = [p for p in candidates if p.title.casefold() not in known]
    logger.info("Window {} to {} | {} new candidates", start, end, len(candidates))
    if len(candidates) < 3:
        raise RuntimeError("Not enough distinct new papers")
    try:
        ranked = executor.reranker.rerank(candidates, corpus)
        method = config.executor.reranker
    except Exception as exc:
        logger.warning("Embedding model unavailable ({}), using TF-IDF", type(exc).__name__)
        ranked = LexicalFallback(config).rerank(candidates, corpus)
        method = "TF-IDF"
    selected = ranked[:5]
    logger.info("Ranking method: {}", method)
    for p in selected:
        logger.info("Selected {} score {:.4f}", p.url, p.score)
    import os
    if os.getenv("ARXIV_RANK_ONLY") == "1":
        return
    client = executor.openai_client.with_options(timeout=25, max_retries=0)
    for p in selected:
        p.generate_tldr(client, config.llm)
        p.translate_abstract(client, config.llm)
        if not p.abstract_zh:
            p.translate_abstract(client, config.llm)
        if not p.abstract_zh:
            raise RuntimeError(f"No translation for {p.url}")
        p.title = escape(p.title)
        p.authors = [escape(a) for a in p.authors]
        p.tldr = escape(p.tldr or "")
    heading = (f"<h2>RAG · 近七天论文推荐</h2><p>{start:%Y-%m-%d %H:%M} – "
               f"{end:%Y-%m-%d %H:%M} UTC · {len(corpus)} 篇 Zotero 文献 · "
               f"{len(candidates)} 篇候选 · {len(selected)} 篇推荐 · {escape(method)}</p>")
    send_email(config, render_email(selected).replace("<body>", "<body>" + heading, 1))
    logger.info("Sent bilingual digest")


if __name__ == "__main__":
    main()
