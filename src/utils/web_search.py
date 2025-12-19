"""Web search utilities: SerpAPI integration if available, DuckDuckGo HTML fallback.

Provides `search_web(query, top_k)` which returns a list of `Document` objects
with `page_content` and metadata['source'] set to the URL.
"""
from typing import List, Optional
import os
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document


def _serpapi_search(query: str, top_k: int, api_key: str) -> List[dict]:
    params = {
        'q': query,
        'api_key': api_key,
        'num': top_k
    }
    resp = requests.get('https://serpapi.com/search.json', params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    results = []
    for r in data.get('organic_results', [])[:top_k]:
        link = r.get('link') or r.get('url')
        snippet = r.get('snippet') or r.get('snippet_highlighted') or ''
        if link:
            results.append({'link': link, 'snippet': snippet})
    return results


def _duckduckgo_search(query: str, top_k: int) -> List[dict]:
    # Use the HTML endpoint which returns simple HTML results
    resp = requests.post('https://html.duckduckgo.com/html/', data={'q': query}, timeout=10)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, 'html.parser')
    results = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        # Filter typical result links (skip anchors, javascript)
        if href.startswith('http'):
            text = a.get_text(strip=True)
            results.append({'link': href, 'snippet': text})
        if len(results) >= top_k:
            break
    return results


def _fetch_page_text(url: str, timeout: int = 8) -> str:
    try:
        resp = requests.get(url, timeout=timeout, headers={'User-Agent': os.getenv('USER_AGENT','DocRAG/1.0')})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, 'html.parser')
        # Remove scripts/styles
        for s in soup(['script', 'style', 'noscript']):
            s.decompose()
        text = soup.get_text(separator='\n')
        # Collapse whitespace
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return '\n'.join(lines[:2000])  # limit size
    except Exception:
        return ''


def search_web(query: str, top_k: int = 3) -> List[Document]:
    """Search the web and return short Documents for top results.

    Tries SerpAPI if `SERPAPI_API_KEY` env var is set, otherwise falls back to
    DuckDuckGo HTML scraping.
    """
    api_key = os.getenv('SERPAPI_API_KEY')
    results: List[dict] = []
    try:
        if api_key:
            results = _serpapi_search(query, top_k, api_key)
        else:
            results = _duckduckgo_search(query, top_k)
    except Exception:
        # On any failure, try duckduckgo fallback
        try:
            results = _duckduckgo_search(query, top_k)
        except Exception:
            results = []

    docs: List[Document] = []
    for r in results[:top_k]:
        url = r.get('link')
        snippet = r.get('snippet', '')
        if not url:
            continue
        text = _fetch_page_text(url)
        content = ''
        if snippet:
            content += snippet + '\n\n'
        content += text or ''
        if not content.strip():
            continue
        docs.append(Document(page_content=content, metadata={'source': url}))

    return docs
