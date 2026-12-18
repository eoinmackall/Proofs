import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from proofs.core import streams
from proofs.planning.decisions import decide
from proofs.planning.records import Plan
from proofs.planning.storage import PlanStore


def plan(title='Induction', parents=(), important=()):
    return Plan.parse({'parents': list(parents), 'title': title, 'plan_summary': 'Strategy',
                       'priorities': ['Establish base case', 'Inductive step'],
                       'important_lemmas': [{'id': lid, 'role': 'base case'} for lid in important]})


class PlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.alice = self.store('alice', 'run1')
        self.bob = self.store('bob', 'run2')

    def store(self, user, run, independent=False):
        return PlanStore(self.root, streams.Writer(self.root / 'plans', user, run, {}), independent)

    def test_hash(self):
        a, b = plan(), plan('B')
        c = plan('C', [a.id, b.id, b.id])
        self.assertEqual(c, plan('C', [b.id, a.id]))
        raw = json.loads(json.dumps(c.view()))
        raw.update(model='other', results=['new'])
        self.assertEqual(Plan.parse(raw), c)
        raw['priorities'].reverse()
        self.assertNotEqual(Plan.parse(raw).id, c.id)

    def test_collaboration(self):
        a = plan()
        b = plan('Combine', [a.id])
        self.alice.publish({}, a)
        self.alice.publish({'L1': a.id, 'L2': a.id})
        path = self.alice.writer.directory / '000001.jsonl'
        before = path.read_bytes()
        self.bob.publish({'L3': a.id, 'L4': a.id}, b)
        self.bob.publish({'L3': a.id})  # replay
        self.assertEqual(path.read_bytes(), before)
        g = self.alice.load()
        self.assertEqual(g.results[a.id], {'L1', 'L2', 'L3', 'L4'})
        self.assertEqual(g.children[a.id], {b.id})
        self.assertEqual(g.search('combine'), [b.id])
        self.assertEqual(g.search('inductive'), [b.id, a.id])
        self.store('alice', 'other').publish({}, plan('private'))
        # An independent read must not even inspect the corrupt stream.
        with (self.bob.writer.directory / '000001.jsonl').open('a') as f:
            f.write('bad record\n')
        g = self.store('alice', 'run1', True).load()
        self.assertEqual(g.recent(), [a.id])
        self.assertEqual(g.results[a.id], {'L1', 'L2'})
        self.assertNotIn(a.id, g.children)
        with self.assertRaises(ValueError):
            decide({'action': 'select_plan', 'id': b.id}, g, a, None)
        with self.assertRaises(ValueError):
            decide({'action': 'write_plan', 'title': 'B', 'plan_summary': 'test',
                    'parents': [b.id], 'priorities': ['base']}, g, a, None)
        with self.assertWarnsRegex(UserWarning, 'external planning data'):
            g = self.alice.load()
        self.assertIn(b.id, g.plans)
        with self.assertRaises(streams.StreamError):
            self.bob.load()

    def test_traversal(self):
        a = plan()
        b, c = plan('B', [a.id]), plan('C', [a.id])
        d = plan('D', [b.id, c.id])
        for node in (d, c, a, b):
            self.alice.publish({}, node)
        g = self.alice.load()
        self.assertEqual(g.traverse(d.id, 'ancestors', 1), sorted([b.id, c.id]))
        self.assertEqual(g.traverse(a.id, 'descendants', 2), sorted([b.id, c.id]) + [d.id])
        self.assertIs(decide({'action': 'keep_current_plan'}, g, a, None), a)
        self.assertEqual(decide({'action': 'select_plan', 'id': c.id}, g, a, None), c)
        with self.assertRaises(ValueError):
            decide({'action': 'keep_current_plan'}, g, None, None)
        raw = json.loads(json.dumps(plan('X', important=['L1']).view()))
        dag = SimpleNamespace(lemmas={'L1': {}}, suspension=lambda: SimpleNamespace(suspended={'L1'}))
        with self.assertRaises(ValueError):
            decide({**raw, 'action': 'write_plan'}, g, a, dag)

    def test_incremental_snapshots_and_removal(self):
        a, b = plan(), plan('B')
        self.alice.publish({}, a)
        first = self.alice.load()
        with patch.object(streams.Reader, 'records', side_effect=AssertionError('unchanged file reread')):
            self.assertIs(self.alice.load(), first)
        self.alice.publish({'new': a.id}, b)
        with patch.object(Plan, 'parse', wraps=Plan.parse) as parse:
            second = self.alice.load()
            self.assertEqual(parse.call_count, 1)  # only the appended plan
        self.assertNotIn(b.id, first.plans)
        self.assertNotIn(a.id, first.results)
        self.assertEqual(second.results[a.id], {'new'})
        self.assertEqual(second.search('B'), [b.id])
        (self.alice.writer.directory / '000001.jsonl').unlink()
        self.assertFalse(self.alice.load().plans)
        self.assertIn(b.id, second.plans)

    def test_foreign_errors_and_missing_fields(self):
        warnings = []
        store = PlanStore(self.root, self.alice.writer, False, warnings.append)
        a, b = plan(), plan('B')
        self.alice.publish({}, a)
        self.bob.writer.append({'type': 'results', 'version': 1, 'plan_id': a.id})
        self.bob.writer.append({'type': 'plan', 'version': 2})
        self.bob.writer.append({'type': 'plan', 'version': 1, **b.view(), 'created_at': None})
        graph = store.load()
        self.assertEqual(graph.recent(), [a.id, b.id])
        self.assertNotIn(a.id, graph.results)
        self.assertEqual(len(warnings), 2)
        self.bob.writer.append({'type': 'results', 'version': 1, 'plan_id': a.id, 'lemma_ids': ['x']})
        self.assertEqual(store.load().results[a.id], {'x'})
        self.assertEqual(len(warnings), 2)
        with self.assertRaisesRegex(streams.StreamError, 'missing lemma_ids'):
            self.bob.publish({}, b)

    def test_unreadable_external_directory(self):
        self.bob.publish({}, plan('B'))
        entries = streams.entries
        def read(path):
            if path == self.bob.writer.directory:
                raise PermissionError('unreadable')
            return entries(path)
        with patch.object(streams, 'entries', side_effect=read):
            with self.assertWarnsRegex(UserWarning, 'unreadable'):
                self.assertFalse(self.alice.load().plans)
            with self.assertRaises(streams.StreamError):
                self.bob.load()
        self.assertEqual(len(self.alice.load().plans), 1)

    def test_independent_does_not_enumerate(self):
        self.alice.publish({}, plan())
        self.bob.publish({}, plan('B'))
        store = self.store('alice', 'run1', True)
        with patch.object(streams, 'entries', wraps=streams.entries) as entries:
            self.assertEqual(store.load().recent(), [plan().id])
        entries.assert_called_once_with(self.alice.writer.directory)

    def test_invalid_hash(self):
        self.alice.writer.append({'type': 'plan', 'version': 1, **plan().view(), 'id': 'a' * 64})
        with self.assertRaisesRegex(streams.StreamError, 'hash'):
            self.alice.load()
