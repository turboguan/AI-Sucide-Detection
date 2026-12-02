"""Bounded PubMed ingestion and local evidence retrieval for population-health research.

No clinical records. No full-text scraping. Author-name matches are candidates, not verified identities.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

BASE = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
QUERIES = {
    'local_anchor_candidates': '(Yip PSF[Author] OR Yip PS[Author]) AND (suicide[Title/Abstract] OR "mental health"[Title/Abstract])',
    'global_methods': '(suicide[Title/Abstract] OR "population mental health"[Title/Abstract]) AND (nowcasting[Title/Abstract] OR surveillance[Title/Abstract] OR forecasting[Title/Abstract] OR "early warning"[Title/Abstract] OR "time series"[Title/Abstract])',
}
STOP = set('a an and as at by for from in is of on or the to with what how can should'.split())
MAX_RECORDS = 5000


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def node_text(node):
    return ' '.join(''.join(node.itertext()).split()) if node is not None else ''


def parse_pubmed(xml):
    root = ET.fromstring(xml)
    if root.tag != 'PubmedArticleSet' or root.find('.//ERROR') is not None:
        raise ValueError('Unexpected or failed PubMed XML response')
    records = []
    for entry in root.findall('PubmedArticle'):
        med = entry.find('MedlineCitation')
        article = med.find('Article') if med is not None else None
        if article is None:
            continue
        pmid = node_text(med.find('PMID'))
        title = node_text(article.find('ArticleTitle'))
        if not pmid.isdigit() or not title:
            continue
        sections = []
        for item in article.findall('Abstract/AbstractText'):
            text = node_text(item)
            if text:
                sections.append({'label': item.get('Label', ''), 'text': text})
        authors = []
        for a in article.findall('AuthorList/Author'):
            authors.append({'name': ' '.join(filter(None, [node_text(a.find('ForeName')), node_text(a.find('LastName'))])) or node_text(a.find('CollectiveName')), 'initials': node_text(a.find('Initials')), 'identifiers': [{'source': i.get('Source', ''), 'value': node_text(i)} for i in a.findall('Identifier')]})
        year = node_text(article.find('Journal/JournalIssue/PubDate/Year'))
        if not year:
            year = node_text(article.find('Journal/JournalIssue/PubDate/MedlineDate'))
        doi = next((node_text(x) for x in entry.findall('PubmedData/ArticleIdList/ArticleId') if x.get('IdType') == 'doi'), '')
        types = [node_text(x) for x in article.findall('PublicationTypeList/PublicationType')]
        flags = [x for x in types if 'retract' in x.lower() or 'expression of concern' in x.lower()]
        flags += [x.get('RefType') for x in med.findall('CommentsCorrectionsList/CommentsCorrections') if 'retract' in x.get('RefType', '').lower() or 'expressionofconcern' in x.get('RefType', '').lower()]
        records.append({'id': 'PMID:'+pmid, 'pmid':pmid, 'title':title,'year':year,'doi':doi,'journal':node_text(article.find('Journal/Title')),'authors':authors,'abstract_sections':sections,'publication_types':types,'integrity_flags':flags,'url':'https://pubmed.ncbi.nlm.nih.gov/'+pmid+'/'})
    return records


class PubMedClient:
    def __init__(self, email, tool='population_health_ai_lab', transport=None):
        if not email or '@' not in email:
            raise ValueError('Set NCBI_EMAIL to your contact address')
        self.email, self.tool, self.transport = email, tool, transport
        self.last = 0.0

    def get(self, endpoint, **params):
        if endpoint not in ('esearch.fcgi','efetch.fcgi'):
            raise ValueError('Unregistered endpoint')
        params.update(db='pubmed',email=self.email,tool=self.tool)
        if self.transport:
            return self.transport(endpoint, params)
        # Serial requests at no more than two per second; no key or email in logs.
        time.sleep(max(0, .5-(time.monotonic()-self.last)))
        self.last = time.monotonic()
        req = Request(BASE+endpoint+'?'+urlencode(params),headers={'User-Agent':self.tool})
        with urlopen(req, timeout=45) as response:
            data = response.read(20_000_001)
        if len(data)>20_000_000:
            raise ValueError('PubMed response exceeds size limit')
        return data

    def search(self, query, limit):
        if not 1<=limit<=MAX_RECORDS:
            raise ValueError('Invalid search limit')
        result = json.loads(self.get('esearch.fcgi', term=query, retmode='json', retmax=limit, sort='relevance'))
        if 'error' in result or 'esearchresult' not in result:
            raise ValueError('PubMed search failed')
        result = result['esearchresult']
        if 'ERROR' in result or result.get('errorlist'):
            raise ValueError('PubMed query error')
        ids = result['idlist']
        if len(ids)>limit or any(not str(x).isdigit() for x in ids):
            raise ValueError('Invalid PubMed identifiers')
        return int(result['count']), list(dict.fromkeys(map(str, ids)))

    def fetch(self, ids):
        rows = []
        for i in range(0,len(ids),100):
            rows.extend(parse_pubmed(self.get('efetch.fcgi',id=','.join(ids[i:i+100]),retmode='xml')))
        return rows


def build_snapshot(client, out, per_query=100, queries=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError('Use a fresh snapshot path')
    queries = QUERIES if queries is None else queries
    records, audit = {}, []
    for label, query in queries.items():
        count, ids = client.search(query, per_query)
        batch = client.fetch(ids)
        found = set()
        for row in batch:
            if row['pmid'] not in ids:
                raise ValueError('Unexpected record returned')
            found.add(row['pmid'])
            row = records.setdefault(row['id'], {**row, 'collections':[]})
            if label not in row['collections']:
                row['collections'].append(label)
        audit.append({'collection':label,'query':query,'reported_count':count,'requested_pmids':ids,'missing_pmids':sorted(set(ids)-found),'limit':per_query,'truncated':count>len(ids),'fetched':len(found)})
    payload = {'schema_version':1,'source':'PubMed E-utilities','retrieved_utc':datetime.now(timezone.utc).isoformat(),'queries':audit,'records':sorted(records.values(),key=lambda x:x['id']),'identity_note':'Local anchor is an author-name candidate collection; confirm identity before author-specific claims.','rights_note':'Abstracts may be copyrighted. Keep snapshot local and verify permissions before redistribution or external model use.'}
    payload['snapshot_sha256']=fingerprint(payload)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        json.dump(payload,f,ensure_ascii=False,indent=2)
    return payload


def tokens(text):
    return [x for x in re.findall(r'[a-z][a-z0-9]+',text.lower()) if x not in STOP]


class EvidenceIndex:
    def __init__(self, path, allow_abstract_excerpts=False):
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        expected=data.pop('snapshot_sha256')
        if fingerprint(data)!=expected or data.get('schema_version')!=1:
            raise ValueError('Snapshot hash or schema mismatch')
        self.snapshot_sha256=expected
        self.rows={}
        self.allow_abstract_excerpts=allow_abstract_excerpts
        for row in data['records']:
            if row['id'] in self.rows:
                raise ValueError('Duplicate record')
            # Conservative exclusion of known flagged records; not a complete retraction service.
            if not row.get('integrity_flags'):
                self.rows[row['id']]=row
        self.docs={k:Counter(tokens(r['title']+' '+r['title']+' '+' '.join(s['text'] for s in r['abstract_sections']))) for k,r in self.rows.items()}
        self.df=Counter(t for doc in self.docs.values() for t in doc)
        self.avg=max(1,sum(sum(c.values()) for c in self.docs.values())/max(1,len(self.docs)))

    def search(self, query, limit=5):
        if not isinstance(query,str) or not query.strip() or len(query)>600 or not 1<=limit<=8:
            raise ValueError('Invalid evidence search')
        terms=set(tokens(query))
        scored=[]
        for k,doc in self.docs.items():
            norm=1.2*(.25+.75*sum(doc.values())/self.avg)
            score=sum(math.log(1+(len(self.docs)-self.df[t]+.5)/(self.df[t]+.5))*doc[t]*2.2/(doc[t]+norm) for t in terms if doc[t])
            if score>0:
                scored.append((score,k))
        hits=[]
        for score,k in sorted(scored,key=lambda x:(-x[0],x[1]))[:limit]:
            r=self.rows[k]
            hit={'id':k,'title':r['title'],'year':r['year'],'doi':r['doi'],'url':r['url'],'collections':r['collections'],'score':round(score,6),'abstract_available':bool(r['abstract_sections']),'evidence_level':'title_metadata_only'}
            if self.allow_abstract_excerpts and r['abstract_sections']:
                # Short source excerpt only, never treat it as a verified claim.
                section=max(enumerate(r['abstract_sections']),key=lambda x:len(terms.intersection(tokens(x[1]['text']))))
                sentence=max(re.split(r'(?<=[.!?])\s+',section[1]['text']),key=lambda x:len(terms.intersection(tokens(x))))
                hit.update(excerpt=sentence[:220],section_index=section[0],section_sha256=fingerprint(section[1]),evidence_level='abstract_excerpt_unreviewed')
            hits.append(hit)
        return hits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--per-query',type=int,default=100)
    a=p.parse_args()
    data=build_snapshot(PubMedClient(os.environ.get('NCBI_EMAIL'),os.environ.get('NCBI_TOOL','population_health_ai_lab')),a.out,a.per_query)
    print(json.dumps({'records':len(data['records']),'snapshot_sha256':data['snapshot_sha256'],'queries':[{k:v for k,v in x.items() if k!='requested_pmids'} for x in data['queries']]},indent=2))


if __name__=='__main__':
    main()
