import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research import nowcasting_lab as n


class EarlyStop(n.Fixture):
    def __init__(self, duplicate=False):
        self.contexts=[]
        self.duplicate=duplicate

    def ask(self,stage,context):
        # Copy histories to avoid aliasing with later rounds.
        self.contexts.append((stage,json.loads(json.dumps(context))))
        if stage=='propose':
            spec={**n.BASELINE,'family':'log_ridge','features':['proxy','trend'],
                  'ridge':1 if self.duplicate else context['attempt']}
            return {'hypothesis':'Synthetic hypothesis','rationale':'Scripted test',
                    'spec':spec,'evidence_ids':[]}
        if stage=='review':
            return {'decision':'stop','rationale':'Scripted early stop'}
        return super().ask(stage,context)


class IterationProtocolTests(unittest.TestCase):
    def test_stop_override_and_history(self):
        with tempfile.TemporaryDirectory() as root:
            a=EarlyStop()
            out=Path(root)/'bounded'
            result=n.mission(a,n.Executor(),out,attempts=3,min_attempts=3,mode='dynamic')
            self.assertEqual(result['attempts_completed'],3)
            self.assertEqual(result['minimum_overrides'],2)
            self.assertEqual(result['stop_reason'],'max_attempts')
            self.assertEqual(result['generated_candidates_succeeded'],3)
            history=json.loads((out/'research_history.json').read_text())
            self.assertEqual([r['controller_decision'] for r in history],['explore','explore','stop'])
            proposals=[c for stage,c in a.contexts if stage=='propose']
            self.assertEqual([len(c['research_history']) for c in proposals],[0,1,2])
            self.assertEqual(proposals[1]['research_history'][0]['status'],'evaluated')
            lock=json.loads((out/'model_lock.json').read_text())
            self.assertEqual(lock['history_sha256'],n.sha(n.canonical(history)))
            events=[json.loads(x) for x in (out/'audit.jsonl').read_text().splitlines()]
            self.assertEqual([x['event'] for x in events][-2:],['model_locked','heldout_scored'])

    def test_control_allows_early_stop(self):
        with tempfile.TemporaryDirectory() as root:
            result=n.mission(EarlyStop(),n.Executor(),Path(root)/'control',attempts=3,min_attempts=1)
            self.assertEqual(result['attempts_completed'],1)
            self.assertEqual(result['minimum_overrides'],0)
            self.assertEqual(result['stop_reason'],'reviewer_stop')

    def test_duplicate_attempts_are_not_successful_experiments(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'repeat'
            result=n.mission(EarlyStop(duplicate=True),n.Executor(),out,attempts=3,min_attempts=3)
            self.assertEqual(result['attempts_completed'],3)
            self.assertEqual(result['generated_candidates_succeeded'],1)
            self.assertEqual(result['duplicate_rejections'],2)
            history=json.loads((out/'research_history.json').read_text())
            self.assertEqual(history[1]['status'],'rejected')

    def test_effective_spec_signature(self):
        spec={**n.BASELINE,'family':'log_ridge','features':['proxy','trend']}
        same={**spec,'features':['trend','proxy'],'bandwidth':2,'shrinkage':15,'ridge':1.0}
        self.assertEqual(n.method_signature(spec),n.method_signature(same))
        self.assertNotEqual(n.method_signature(spec),n.method_signature({**spec,'ridge':2}))

    def test_minimum_cannot_override_budget(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'budget'
            with self.assertRaisesRegex(RuntimeError,'model_call_budget_exhausted'):
                n.mission(EarlyStop(),n.Executor(),out,attempts=3,min_attempts=3,budget=2)
            self.assertFalse((out/'model_lock.json').exists())
            self.assertFalse((out/'heldout_predictions.json').exists())

    def test_invalid_minimum(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError,'invalid_min_attempts'):
                n.mission(EarlyStop(),n.Executor(),Path(root)/'invalid',attempts=1,min_attempts=3)

    def test_configurable_endpoint(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'dummy-test-key','OPENAI_BASE_URL':'https://example.invalid/v1/'}):
            self.assertEqual(n.Live('fixture-model','spec').base_url,'https://example.invalid/v1')
        with patch.dict(os.environ,{'OPENAI_API_KEY':'dummy-test-key','OPENAI_BASE_URL':'https://example.invalid/v1?key=bad'}):
            with self.assertRaisesRegex(ValueError,'invalid_OPENAI_BASE_URL'):
                n.Live('fixture-model','spec')


if __name__=='__main__':
    unittest.main()
