"""Small primary-source cache for the active local research iteration."""
import concurrent.futures
from pathlib import Path
import time
import requests
from bs4 import BeautifulSoup
from .common import ROOT,save,sha


PAPERS={
    '2609.14343':'BIG-CBF: Behavior-Imagination-Guided Control Barrier Function with Shared Uncertainty for Mobile Robot Navigation',
    '2409.17618':'Learning Occlusion-aware Decision-making from Agent Interaction via Active Perception',
    '2010.02966':'Reinforcement Learning with Random Delays',
}


def fetch(item):
    identifier,title=item;folder=ROOT/'literature';folder.mkdir(parents=True,exist_ok=True)
    target=folder/f'{identifier}.txt';url=f'https://arxiv.org/html/{identifier}'
    if target.exists():return dict(id=identifier,title=title,url=url,cached=True,sha256=sha(target))
    response=requests.get(url,timeout=(10,40));response.raise_for_status()
    assert len(response.content)<4_000_000,'Unexpectedly large source; inspect before downloading'
    soup=BeautifulSoup(response.text,'html.parser')
    for element in soup(['script','style','nav']):element.decompose()
    text=soup.get_text(' ',strip=True)
    assert len(text)>1000
    target.write_text(text,encoding='utf-8')
    return dict(id=identifier,title=title,url=url,bytes=len(response.content),text_chars=len(text),sha256=sha(target))


def main():
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(fetch,item):item for item in PAPERS.items()}
        for f in concurrent.futures.as_completed(futures):
            try:results.append(f.result())
            except Exception as exc:results.append(dict(id=futures[f][0],error=repr(exc)))
    save(ROOT/'literature/primary_sources.json',dict(results=results,
        earlier_sources_preserved='research/sources_stage4b/',
        scholarly_lookup='SciSpace search and full-record fetch for BIG-CBF and Pad-AI',
        unavailable_tool='sider_scholar.arxiv_work_info returned Unknown tool; continued using primary web records'))
    print(results,flush=True)


if __name__=='__main__':main()
