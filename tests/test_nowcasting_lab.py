import json
import tempfile
import unittest
from pathlib import Path

from research import nowcasting_lab as n
from research import pilot


class NowcastingTests(unittest.TestCase):
    def test_origin_information_boundary(self):
        d=pilot.synthetic()
        origin=n.DEV[0]
        payload=n.origin_payload(d,origin,pilot.DEV_END)
        self.assertEqual(set(payload['target']),{'week','proxy'})
        self.assertTrue(all(r['week']<origin and d['available'][r['week']]<=origin for r in payload['train']))
        for t in n.TEST:
            p=n.origin_payload(d,t,pilot.DEV_END)
            self.assertTrue(all(r['week']<pilot.DEV_END for r in p['train']))

    def test_compiler_bounded_and_reproducible(self):
        spec={**n.BASELINE,'family':'log_ridge','features':['proxy','season']}
        source=n.compile_method(spec)
        self.assertEqual(source,n.compile_method(dict(reversed(list(spec.items())))))
        e=n.Executor()
        payload=n.origin_payload(pilot.synthetic(),n.DEV[0],pilot.DEV_END)
        self.assertGreater(e.run(source,payload,compiled=True),0)
        self.assertEqual(e.run(source,payload,compiled=True),e.run(source,payload,compiled=True))
        for bad in [{**spec,'ridge':-1},{**spec,'features':['proxy','proxy']},{**spec,'ridge':float('nan')},{**spec,'family':'exec'}]:
            with self.assertRaises(ValueError):n.compile_method(bad)

    def test_docker_required_for_untrusted_python(self):
        e=n.Executor()
        with self.assertRaisesRegex(n.ExecutionError,'requires_docker'):
            e.run('print("not executed")',{},compiled=False)
        with self.assertRaises(ValueError):
            n.Executor('docker','python:3.11-slim')
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                n.mission(n.Fixture(),e,Path(root)/'run',code_mode='python')

    def test_compiler_provenance_gate(self):
        e=n.Executor()
        source=n.compile_method(n.BASELINE)
        self.assertTrue(n.trusted_compiler_source(source))
        self.assertFalse(n.trusted_compiler_source(source+'\n# tampered'))
        with self.assertRaisesRegex(n.ExecutionError,'requires_docker'):
            e.run('print("arbitrary code")',{},compiled=True)

    def test_output_contract(self):
        e=n.Executor()
        # Noncompiler programs must be rejected before execution, even with the flag.
        for source in ['print("{}")','print(\'{"mean":-1}\')','print("x"*9000)']:
            with self.assertRaises(n.ExecutionError):e.run(source,{},compiled=True)

    def test_end_to_end_correction_and_lock(self):
        class Observed(n.Fixture):
            def __init__(self):self.stages=[]
            def ask(self,stage,context):
                self.stages.append((stage,context))
                self.assert_no_test(context)
                return super().ask(stage,context)
            def assert_no_test(self,context):
                assert 'heldout' not in context
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'run'; a=Observed()
            result=n.mission(a,n.Executor(),out)
            self.assertEqual(result['status'],'SYNTHETIC_FIXTURE_ONLY')
            self.assertEqual(result['rejected'],1)
            self.assertEqual(result['heldout']['n'],len(n.TEST))
            self.assertEqual(result['calls'],6)
            lock=json.loads((out/'model_lock.json').read_text())
            source=(out/(lock['selected']+'.py')).read_text()
            self.assertEqual(n.sha(source),lock['source_sha256'])
            events=[json.loads(x) for x in (out/'audit.jsonl').read_text().splitlines()]
            self.assertEqual([x['event'] for x in events][-2:],['model_locked','heldout_scored'])
            self.assertIn('invalid_ridge',next(x['reason'] for x in events if x['event']=='candidate_rejected'))
            proposals=[c for s,c in a.stages if s=='propose']
            self.assertIn('invalid_ridge',proposals[1]['feedback'])
            self.assertTrue((out/'report.md').is_file())

    def test_integrated_organisations(self):
        with tempfile.TemporaryDirectory() as root:
            for mode in ('single','fixed','dynamic'):
                out=Path(root)/mode
                result=n.mission(n.Fixture(),n.Executor(),out,mode=mode)
                events=[json.loads(x) for x in (out/'audit.jsonl').read_text().splitlines()]
                teams=[x['roles'] for x in events if x['event']=='team']
                self.assertEqual(result['mode'],mode)
                self.assertEqual(result['calls'],{'single':6,'fixed':15,'dynamic':15}[mode])
                self.assertEqual(len(teams),3)
                if mode=='dynamic':self.assertNotEqual(teams[0],teams[1])
                if mode=='single':self.assertEqual(teams,[[],[],[]])
                if mode=='fixed':self.assertEqual(teams[0],teams[1])
                self.assertEqual(result['rejected'],1)

    def test_call_budget_aborts_before_lock(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'run'
            with self.assertRaisesRegex(RuntimeError,'model_call_budget_exhausted'):
                n.mission(n.Fixture(),n.Executor(),out,mode='dynamic',budget=1)
            self.assertFalse((out/'model_lock.json').exists())
            self.assertFalse((out/'heldout_predictions.json').exists())

    def test_literature_integrated_with_team(self):
        from test_literature import fixture_snapshot
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); fixture_snapshot(root/'snapshot.json')
            index=n.EvidenceIndex(root/'snapshot.json')
            result=n.mission(n.Fixture(),n.Executor(),root/'run',mode='dynamic',literature=index)
            lock=json.loads((root/'run'/'model_lock.json').read_text())
            self.assertEqual(lock['literature_sha256'],index.snapshot_sha256)
            self.assertEqual(result['calls'],18)
            self.assertTrue(any(x['evidence_ids']==['PMID:999001'] for x in lock['development']))

    def test_invalid_evidence_id_rejected(self):
        class Bad(n.Fixture):
            def ask(self,stage,context):
                if stage=='propose':
                    return {'hypothesis':'fixture','rationale':'fixture','spec':n.BASELINE,'evidence_ids':['PMID:fake']}
                return super().ask(stage,context)
        with tempfile.TemporaryDirectory() as root:
            result=n.mission(Bad(),n.Executor(),Path(root)/'run',attempts=1)
            self.assertEqual(result['rejected'],1)
            self.assertEqual(result['selected'],'baseline')


if __name__=='__main__':
    unittest.main()
