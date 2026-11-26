"""Import a user-owned catalogue without including any corpus in application code.

Manifests, sources, chunk files and reports belong under the ignored data folder.
Run `uv run python -m inner_insights.corpus --help` for the available stages.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.parse import urlparse
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import httpx
import psycopg
from pgvector.psycopg import register_vector

from ingest_embeddings import (RunIdentity, batches, encode, file_sha256,
                               pending_chunks, read_chunks, save_batch, LOCK_KEY)
from semantic_search import MODEL, load_query_model
from .engine import Config
from .reader import prepare_reader

REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'

BASE_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS public.book_chunks (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 source_file text NOT NULL, page_start integer NOT NULL, page_end integer NOT NULL,
 chunk_number integer NOT NULL, content text NOT NULL,
 embedding_model text NOT NULL, embedding vector(768) NOT NULL,
 embedding_text text NOT NULL, metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
 dataset_sha256 text NOT NULL, embedding_input_sha256 text NOT NULL,
 embedding_revision text NOT NULL, embedding_precision text NOT NULL,
 UNIQUE(source_file,chunk_number)
);
"""


def connect():
    config = Config.from_env()
    return psycopg.connect(host=config.host, port=config.port, dbname=config.database,
                          user=config.user, password=config.password,
                          autocommit=True, connect_timeout=15)


def documents(manifest):
    records = json.loads(manifest.read_text(encoding='utf-8'))['documents']
    seen = set()
    for record in records:
        for key in ('id', 'author', 'title', 'path', 'source_url', 'rights'):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f'Manifest requires a nonempty {key}')
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', record['id']) or record['id'] in seen:
            raise ValueError('Document IDs must be unique, stable, safe filenames')
        seen.add(record['id'])
        path = (manifest.parent / record['path']).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError('Source paths must stay inside the manifest directory')
        if record.get('error'):
            raise ValueError(f"Resolve the acquisition error for {record['id']} before importing")
        yield record, path


def download(manifest, delay=2):
    """One request at a time, cached files reused; never crawl a website."""
    with httpx.Client(follow_redirects=True, timeout=120,
                      headers={'User-Agent': 'inner-insights-personal-library/1.0'}) as client:
        for record, path in documents(manifest):
            if path.exists():
                print(f"Cached {record['id']}", flush=True)
                continue
            url = record.get('download_url')
            if not url or urlparse(url).scheme != 'https':
                raise ValueError('Provide an explicit permitted HTTPS download_url')
            time.sleep(max(2, delay))
            response = client.get(url)
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + '.part')
            temporary.write_bytes(response.content)
            temporary.replace(path)
            print(f"Downloaded {record['id']} ({len(response.content):,} bytes)", flush=True)


def clean(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\xa0', ' ')
    return re.sub(r'\n{3,}', '\n\n', re.sub(r'[ \t]+', ' ', text)).strip()


def html_sections(raw, selector=None):
    """Keep headings and text blocks; exclude navigation and publisher wrappers.

    A heading starts a section; paragraph and verse boundaries survive. This
    deliberately uses document structure rather than guessing chapters by name.
    Every extractor output is saved privately for inspection before embedding.
    """
    soup = BeautifulSoup(raw, 'html.parser')
    for node in soup.select('script,style,nav,header,footer,#pg-header,#pg-footer,.pgheader,.pgfooter,.toc,#toc,#pg-toc'):
        node.decompose()
    for node in list(soup.find_all(['pre','div','p'])):
        if node.parent and not node.find(['div','p','pre']) and re.search(r'\*\*\*\s*(?:START|END) OF (?:THE|THIS) PROJECT GUTENBERG',node.get_text(),re.I):
            node.decompose()
    root = soup.select_one(selector) if selector else soup.body or soup
    if root is None:
        raise ValueError(f'Content selector did not match: {selector}')
    for br in root.find_all('br'):
        br.replace_with('\ufdd0')  # Preserve explicit verse breaks through reflow.
    heading, parts, result = 'Opening', [], []
    blocks = root.find_all(['h1','h2','h3','h4','h5','h6','p','pre','blockquote','ul','ol','table'])
    for block in blocks:
        if block.find(['h1','h2','h3','h4','h5','h6','p','pre','blockquote','ul','ol','table']):
            continue  # Its leaf blocks will be emitted exactly once.
        if block.find_parent(['nav','header','footer']):
            continue
        raw_text = block.get_text('', strip=False)
        text = clean((raw_text if block.name=='pre' else re.sub(r'\s+',' ',raw_text)).replace('\ufdd0','\n'))
        if not text:
            continue
        if block.name.startswith('h'):
            if parts:
                result.append((heading, '\n\n'.join(parts)))
            heading, parts = text, []
        else:
            parts.append(text)
    if parts:
        result.append((heading, '\n\n'.join(parts)))
    if not result:
        text = clean(root.get_text('\n', strip=True))
        if text:
            result = [(heading,text)]
    return result


def extract(record, path):
    kind = record.get('format', path.suffix.lstrip('.')).lower()
    if kind in ('html','htm','xhtml'):
        return [(title, text, i+1) for i,(title,text) in enumerate(html_sections(path.read_bytes(),record.get('content_selector')))]
    if kind == 'txt':
        return [('Text', clean(path.read_text(encoding='utf-8-sig')), 1)]
    if kind == 'pdf':
        import pymupdf
        with pymupdf.open(path) as doc:
            return [(f'Page {i+1}',clean(page.get_text()),i+1) for i,page in enumerate(doc) if page.get_text().strip()]
    if kind in ('se-zip','epub'):
        with ZipFile(path) as archive:
            names = archive.namelist()
            if kind == 'epub':
                container = ET.fromstring(archive.read('META-INF/container.xml'))
                package = next(node.attrib['full-path'] for node in container.iter() if node.tag.endswith('rootfile'))
                opf = ET.fromstring(archive.read(package))
                files = {node.attrib['id']:node.attrib['href'] for node in opf.iter() if node.tag.endswith('}item')}
                base = Path(package).parent
                selected = [(base / files[node.attrib['idref']]).as_posix() for node in opf.iter() if node.tag.endswith('}itemref')]
            else:
                selected = sorted((name for name in names if '/src/epub/text/' in name and name.endswith('.xhtml')),
                                  key=lambda value: [int(part) if part.isdigit() else part for part in re.split(r'(\d+)',value)])
                selected = [name for name in selected if Path(name).stem not in ('titlepage','imprint','colophon','uncopyright','halftitlepage')]
            result=[]
            for name in selected:
                for title,text in html_sections(archive.read(name)):
                    result.append((title,text,len(result)+1))
            return result
    raise ValueError(f'Unsupported input format: {kind}')


def chunk_text(text, prefix, tokenizer, target=320, overlap=48):
    """Return exact source slices, always respecting the model's token limit."""
    header_tokens = len(tokenizer.encode(prefix, add_special_tokens=True))
    budget = min(target, 500-header_tokens)
    if budget < 64 or overlap >= budget:
        raise ValueError('Metadata is too long or overlap exceeds the chunk budget')
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)['offset_mapping']
    position = 0
    while position < len(offsets):
        stop = min(len(offsets),position+budget)
        start = 0 if position == 0 else offsets[position][0]
        end = len(text) if stop == len(offsets) else offsets[stop-1][1]
        while stop > position and len(tokenizer.encode(prefix+text[start:end],add_special_tokens=True)) > 512:
            stop -= 1
            end = offsets[stop-1][1]
        if stop <= position:
            raise ValueError('Cannot encode a source slice without truncation')
        yield start,end,text[start:end]
        if stop == len(offsets):break
        position = max(position+1,stop-overlap)


def chunk(manifest, allow_download=False):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=not allow_download)
    directory=manifest.parent/'chunks';directory.mkdir(exist_ok=True)
    report=[]
    for record,path in documents(manifest):
        sections=extract(record,path)
        source_digest=file_sha256(path)
        if not sections or sum(len(text) for _,text,_ in sections)<100:
            raise ValueError(f"Empty or suspiciously short source: {record['id']}")
        rows=[]
        for number,(title,text,page) in enumerate(sections):
            prefix=f"Author: {record['author']}\nBook: {record['title']}\nSection: {title}\n\n"
            for index,(start,end,content) in enumerate(chunk_text(text,prefix,tokenizer)):
                rows.append({'source_file':f"document:{record['id']}",'chunk_number':len(rows),
                    'page_start':page,'page_end':page,'page_kind':'pdf' if record.get('format')=='pdf' else 'section',
                    'author':record['author'],'collection_title':record['title'],'book_number':1,
                    'book_title':record['title'],'section_number':number,'section_type':'chapter',
                    'section_title':title,'chapter_number':number+1,'chapter_title':title,
                    'chunk_in_section':index,'section_char_start':start,'section_char_end':end,
                    'partial_at_range_end':False,'content':content,'embedding_text':prefix+content,
                    'source_url':record['source_url'],'rights':record['rights'],
                    'translator':record.get('translator'),'source_sha256':source_digest})
        target=directory/f"{record['id']}.jsonl"
        target.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
        report.append({'id':record['id'],'sections':len(sections),'chunks':len(rows),'characters':sum(len(s[1]) for s in sections)})
        print(f"Chunked {record['id']}: {len(sections)} sections, {len(rows)} chunks",flush=True)
    (directory/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


def ingest(manifest, device='auto', allow_download=False, batch_size=16):
    with connect() as conn:
        conn.execute(BASE_SCHEMA)
        register_vector(conn)
        if not conn.execute('SELECT pg_try_advisory_lock(%s)',(LOCK_KEY,)).fetchone()[0]:
            raise ValueError('Another ingestion process is active')
        identities=conn.execute('SELECT DISTINCT embedding_model,embedding_revision FROM public.book_chunks').fetchall()
        if identities and identities != [(MODEL,REVISION)]:
            raise ValueError('Existing embeddings use a different model/revision; use a separate database')
        model=load_query_model(MODEL,REVISION,device,allow_download)
        precision='fp16' if str(model.device).startswith('cuda') else 'fp32'
        report=[]
        for record,_ in documents(manifest):
            path=manifest.parent/'chunks'/f"{record['id']}.jsonl"
            identity=RunIdentity(file_sha256(path),MODEL,REVISION,precision)
            saved=skipped=0
            for batch in batches(read_chunks(path),batch_size):
                pending=pending_chunks(conn,batch,identity)
                skipped+=len(batch)-len(pending)
                if pending:
                    vectors=encode(model,pending,batch_size)
                    save_batch(conn,pending,vectors,identity)
                    saved+=len(pending)
            report.append({'id':record['id'],'saved':saved,'skipped':skipped})
            print(f"Ingested {record['id']}: saved {saved}, skipped {skipped}",flush=True)
        conn.execute('ANALYZE public.book_chunks')
        (manifest.parent/'ingestion-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['download','chunk','ingest','init-db','index','prepare-reader'])
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--allow-model-download',action='store_true')
    args=parser.parse_args()
    if args.batch_size<1:parser.error('Batch size must be positive')
    if args.stage in ('download','chunk','ingest') and args.manifest is None:
        parser.error('This stage requires --manifest')
    if args.stage=='download':download(args.manifest)
    elif args.stage=='chunk':chunk(args.manifest,args.allow_model_download)
    elif args.stage=='ingest':ingest(args.manifest,args.device,args.allow_model_download,args.batch_size)
    elif args.stage=='init-db':
        with connect() as conn:conn.execute(BASE_SCHEMA)
    elif args.stage=='index':
        with connect() as conn:
            conn.execute('CREATE EXTENSION IF NOT EXISTS pg_search')
            conn.execute("SET maintenance_work_mem='256MB'")
            conn.execute('SET max_parallel_maintenance_workers=0')
            conn.execute('CREATE INDEX IF NOT EXISTS book_chunks_bm25 ON public.book_chunks USING bm25(id,embedding_text)')
            conn.execute('ANALYZE public.book_chunks')
    else:
        from psycopg_pool import ConnectionPool
        config=Config.from_env()
        with ConnectionPool('',kwargs={'host':config.host,'port':config.port,'dbname':config.database,
                'user':config.user,'password':config.password,'autocommit':True},min_size=1,max_size=3) as pool:
            prepare_reader(pool,lambda message:print(message,flush=True))


if __name__=='__main__':main()
