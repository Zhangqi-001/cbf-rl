"""Small open-paper cache, independent of the remote training environment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
from bs4 import BeautifulSoup
from .common import save,sha

def fetch(arxiv):
    root=Path('research/sources_stage4b');root.mkdir(exist_ok=True)
    for url in [f'https://arxiv.org/html/{arxiv}',f'https://ar5iv.labs.arxiv.org/html/{arxiv}',f'https://arxiv.org/abs/{arxiv}']:
        try:
            raw=urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0 research reproducibility'}),timeout=25).read()
            soup=BeautifulSoup(raw,'html.parser')
            for node in soup(['script','style','nav','header','footer']):node.decompose()
            article=soup.find('article') or soup.find('main') or soup
            path=root/f'{arxiv}.txt';path.write_text(article.get_text(' ',strip=True),encoding='utf-8')
            record=dict(arxiv=arxiv,url=url,title=soup.title.get_text(' ',strip=True) if soup.title else '',sha256=sha(path),characters=path.stat().st_size)
            save(root/f'{arxiv}.json',record);return record
        except Exception as exc:last=type(exc).__name__
    return dict(arxiv=arxiv,status='unavailable',error=last)
def main():
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(fetch,['2010.15920','2306.13944']))
    save('research/sources_stage4b/fetch_receipt.json',results);print(results)
if __name__=='__main__':main()
