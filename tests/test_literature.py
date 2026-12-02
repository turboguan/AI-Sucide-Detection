import json
import tempfile
from pathlib import Path
import unittest

from research import autonomous_lab as lab
from research import literature as lit


# Invented records and identifiers, exclusively for software tests.
XML = b"""<PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>999001</PMID><Article>
<ArticleTitle>Population count surveillance and nowcasting</ArticleTitle>
<Abstract><AbstractText Label="METHODS">Artificial fixture for delayed labels and calendar models.</AbstractText></Abstract>
<Journal><JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue><Title>Fixture journal</Title></Journal>
<AuthorList><Author><LastName>Example</LastName><ForeName>Test</ForeName><Initials>T</Initials></Author></AuthorList>
</Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.0000/fixture</ArticleId></ArticleIdList></PubmedData></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>999002</PMID><Article>
<ArticleTitle>Population surveillance withdrawn example</ArticleTitle>
<PublicationTypeList><PublicationType>Retracted Publication</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def transport(endpoint, params):
    if endpoint == 'esearch.fcgi':
        return json.dumps({'esearchresult':{'count':'5','idlist':['999001','999002','999003']}}).encode()
    if endpoint == 'efetch.fcgi':
        return XML
    raise AssertionError('Unexpected network request')


def fixture_snapshot(path):
    return lit.build_snapshot(lit.PubMedClient('fixture@example.invalid',transport=transport),path,per_query=3)


class FakeTools:
    seed = 1729
    def __init__(self):
        self.scored=False
    def development(self,name):
        return {'nll':float(lab.MODELS.index(name)+1)}
    def heldout(self,selected,path):
        assert json.loads(path.read_text())['selected']==selected
        self.scored=True
        return {'nll':7.0}


class LiteratureTests(unittest.TestCase):
    def test_parse(self):
        rows=lit.parse_pubmed(XML)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['doi'],'10.0000/fixture')
        self.assertEqual(rows[0]['abstract_sections'][0]['label'],'METHODS')
        self.assertTrue(rows[1]['integrity_flags'])
    def test_dedup_and_audit(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'snapshot.json'; result=fixture_snapshot(path)
            self.assertEqual(len(result['records']),2)
            self.assertEqual(len(result['records'][0]['collections']),2)
            self.assertTrue(all(x['truncated'] and x['missing_pmids']==['999003'] for x in result['queries']))
            self.assertEqual(len(lit.EvidenceIndex(path).rows),1)
            with self.assertRaises(FileExistsError):fixture_snapshot(path)
    def test_evidence_levels(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'snapshot.json';fixture_snapshot(path)
            hit=lit.EvidenceIndex(path).search('population surveillance')[0]
            self.assertEqual(hit['id'],'PMID:999001')
            self.assertNotIn('excerpt',hit)
            self.assertEqual(hit['evidence_level'],'title_metadata_only')
            hit=lit.EvidenceIndex(path,True).search('delayed labels')[0]
            self.assertIn('section_sha256',hit)
            self.assertEqual(hit['evidence_level'],'abstract_excerpt_unreviewed')
            self.assertEqual(lit.EvidenceIndex(path).search('unrelated astronomy'),[])
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'snapshot.json';fixture_snapshot(path)
            data=json.loads(path.read_text());data['records'][0]['title']='tampered';path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):lit.EvidenceIndex(path)
    def test_mission_citations_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture_snapshot(root/'snapshot.json')
            index=lit.EvidenceIndex(root/'snapshot.json')
            result=lab.run_mission(lab.FixtureAdapter(),FakeTools(),root/'run',literature=index)
            self.assertEqual(result['literature_cited_ids'],['PMID:999001'])
            self.assertEqual(result['literature_snapshot_sha256'],index.snapshot_sha256)
            events=[json.loads(x) for x in (root/'run'/'audit.jsonl').read_text().splitlines()]
            self.assertEqual(sum(x['event']=='literature_tool' for x in events),2)
            self.assertEqual(sum(x['event']=='literature_decision' for x in events),2)
    def test_fabricated_citation_fails_closed(self):
        class Bad(lab.FixtureAdapter):
            def ask(self,stage,role,context):
                r=super().ask(stage,role,context)
                if stage=='plan':r['evidence_ids']=['PMID:888888']
                return r
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture_snapshot(root/'snapshot.json');tools=FakeTools()
            with self.assertRaises(ValueError):
                lab.run_mission(Bad(),tools,root/'run',literature=lit.EvidenceIndex(root/'snapshot.json'))
            self.assertFalse(tools.scored)
            self.assertFalse((root/'run'/'model_lock.json').exists())


if __name__=='__main__':
    unittest.main()
