import json
from pathlib import Path
import tempfile
import unittest
from research import autonomous_lab as lab


class FakeTools:
    seed = 1729
    def __init__(self):
        self.scored = False
    def development(self, name):
        assert not self.scored
        return {'nll': float(lab.MODELS.index(name)+1)}
    def heldout(self, selected, path):
        assert json.loads(path.read_text())['selected'] == selected
        self.scored = True
        return {'nll': 9.0}


class CapturingAdapter(lab.FixtureAdapter):
    def __init__(self):
        self.stages = []
    def ask(self, stage, role, context):
        self.stages.append((stage, role, json.loads(json.dumps(context))))
        assert 'heldout' not in json.dumps(context)
        return super().ask(stage, role, context)


class LabTests(unittest.TestCase):
    def run_case(self, mode='dynamic', adapter=None, budget=20):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'run'
            a = adapter or CapturingAdapter()
            tools = FakeTools()
            summary = lab.run_mission(a,tools,out,mode,budget=budget)
            events = [json.loads(x) for x in (out/'audit.jsonl').read_text().splitlines()]
            self.assertTrue(tools.scored)
            return summary,events,a
    def test_dynamic_revision_and_lock(self):
        s,e,a = self.run_case()
        self.assertEqual(s['status'],'SYNTHETIC_FIXTURE_ONLY')
        self.assertEqual(s['rounds'],2)
        self.assertEqual([x['roles'] for x in e if x['event']=='team'],[['statistics','signals'],['statistics','engineering']])
        self.assertLess([x['event'] for x in e].index('model_locked'),[x['event'] for x in e].index('heldout_scored'))
        self.assertEqual(s['calls'],len(a.stages))
    def test_single_and_fixed(self):
        for mode in ['single','fixed']:
            s,e,a = self.run_case(mode)
            self.assertEqual(s['mode'],mode)
            self.assertEqual(any(stage=='expert' for stage,_,_ in a.stages),mode=='fixed')
    def test_budget_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'run'; tools = FakeTools()
            with self.assertRaises(RuntimeError):lab.run_mission(lab.FixtureAdapter(),tools,out,budget=1)
            self.assertFalse(tools.scored);self.assertFalse((out/'model_lock.json').exists())
    def test_unregistered_candidate(self):
        class Bad(lab.FixtureAdapter):
            def ask(self,stage,role,context):
                return {'candidates':['unapproved'],'rationale':'bad'} if stage=='plan' else super().ask(stage,role,context)
        with tempfile.TemporaryDirectory() as d:
            tools=FakeTools()
            with self.assertRaises(ValueError):lab.run_mission(Bad(),tools,Path(d)/'run')
            self.assertFalse(tools.scored)
    def test_wrong_lock(self):
        with tempfile.TemporaryDirectory() as d:
            tools=lab.SyntheticTools(); p=Path(d)/'lock.json';p.write_text('{}')
            with self.assertRaises(ValueError):tools.heldout(lab.MODELS[0],p)


if __name__ == '__main__':
    unittest.main()
