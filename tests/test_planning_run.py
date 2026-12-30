"""No model server: use real prompts, scheduling, stream and checkpoint I/O."""
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from proofs import tools
from proofs.core import checkpoint, startup, streams
from proofs.core.context import Context, Paths
from proofs.core.dag import _verified_hash
from proofs.loops import parallel, prompts, strategies
from proofs.planning.records import Plan
from proofs.planning.state import PlanningState
from proofs.workspace import layout


def proposal(title='Induction', important=()):
    return {'action': 'write_plan', 'title': title, 'parents': [], 'plan_summary': 'Use induction',
            'priorities': ['Base case'], 'important_lemmas': [
                {'id': lid, 'role': 'Establishes the base case'} for lid in important]}


class PlanningCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'conjecture.md').write_text('Conjecture statement')
        self.cp = self.root / 'checkpoints/alice/123/checkpoint.json'
        self.cp.parent.mkdir(parents=True)
        self.ctx = self.context()
        self.p = Plan.parse(proposal())
        self.q = Plan.parse(proposal('Decomposition'))

    def context(self):
        ctx = Context()
        ctx.paths = Paths.from_run_paths(layout.resolve(str(self.root)), str(self.cp))
        ctx.user, ctx.run_id = 'alice', '123'
        ctx.models = Mock()
        ctx.models.for_role.return_value.ctx_budget = 65536
        ctx.models.for_role.return_value.recorded.return_value = 'mock'
        ctx.settings.strategy = 'none'
        ctx.settings.max_loop_restarts = 0
        ctx.loop.agent = 'loop-0'
        ctx.ui = Mock()
        ctx.refresh()
        return ctx

    def state(self):
        return parallel.ParallelState(self.ctx, ['loop-0'], 2, 'Conjecture statement', False)


class RunTests(PlanningCase):
    def test_cli(self):
        for flags in (['--plan', self.p.id[:8]], ['--plan', self.p.id, '--independent'],
                      ['--plan', self.p.id, '--resume', 'a' * 16], ['--make-dependent'],
                      ['--hotkey', 'm', '--menu-hotkey', 'M'], ['--menu-hotkey', 'ab']):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                startup.main(['--conjecture', str(self.root), *flags])
            self.assertEqual(e.exception.code, 2)

    def test_explicit_hotkeys_override_only_defaults(self):
        for toggle, menu, expected, warn in (
            (None, None, ('h', 'm'), False), ('m', None, ('m', ''), True),
            ('hM', None, ('hM', ''), True), ('m', 'k', ('m', 'k'), False),
            (None, 'h', ('', 'h'), True), ('', None, ('', ''), False),
            ('', 'k', ('', ''), False), ('m', '', ('m', ''), False),
        ):
            with self.subTest(toggle=toggle, menu=menu):
                keys, menu_key, warning = startup._hotkeys(toggle, menu)
                self.assertEqual((keys, menu_key), expected)
                self.assertEqual(bool(warning), warn)
                listener = startup.HotKey(keys, menu_key=menu_key)
                listener.available = True
                self.assertEqual('switch between manual and auto' in listener.hint(), bool(keys))
                self.assertEqual('open the menu' in listener.hint(), bool(menu_key))

    @patch.object(parallel, 'STEERING_RETRY_DELAY', 0)
    @patch.object(prompts, '_prompt_tokens', return_value=100)
    def test_initial_planner_rejection_limit_stops_instead_of_waiting_forever(self, _tokens):
        self.ctx.settings.max_iterations = 1
        invalid = ('{"action":"keep_current_plan"}', '', None)
        with patch.object(parallel, 'reason', side_effect=[invalid] * 3) as reason:
            parallel.run_parallel(self.ctx, 1, False)
        self.assertEqual(reason.call_count, 3)
        self.assertTrue(self.ctx.run.failed)
        self.assertIn('no usable initial plan', str(self.ctx.ui.log.call_args_list))
        self.assertIsNone(json.loads(self.cp.read_text())['planning']['active_plan'])

    def test_start_from_hash(self):
        self.ctx.run.initial_plan = self.p.id
        self.ctx.settings.max_iterations = 0  # test startup and shutdown without calling a model
        with self.assertRaisesRegex(checkpoint.RunError, 'No such plan'):
            parallel.run_parallel(self.ctx, 1, False)
        state = self.state()
        state.plan_store.publish({}, self.p)
        state.plan_store.publish({'previous': self.p.id})
        parallel.run_parallel(self.ctx, 1, False)
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        self.assertEqual(cp['planning']['active_plan'], self.p.id)
        self.assertFalse(cp['planning']['unreviewed'])
        self.ctx = self.context()
        resumed = self.state()
        resumed.apply_checkpoint(cp)
        self.assertEqual(resumed.plan, self.p)
        self.assertFalse(resumed.feedback.due(1))

    def test_feedback(self):
        state = PlanningState()
        self.assertTrue(state.due(-1))
        state.active = self.p
        for i in range(5):
            state.record(f'late{i}', self.q.id)
        self.assertFalse(state.due(5))
        for i in range(5):
            state.record(str(i), self.p.id)
        self.assertTrue(state.due(5))
        self.assertFalse(state.due(-1))
        review = state.snapshot()
        state.record('5', self.p.id)
        state.record('6', self.p.id)
        state.apply(self.p, review, set(review.current), self.ctx.dag)
        self.assertEqual(state.snapshot().current, ('5', '6'))
        self.assertEqual(len(state.snapshot().earlier), 5)
        self.assertFalse(state.due(5))
        self.assertTrue(state.due(2))
        self.assertEqual(len(state.unpublished), 12)

    def test_suspension(self):
        p = Plan.parse(proposal(important=['a']))
        feedback = PlanningState(active=p)
        dag = SimpleNamespace(lemmas={'a': {}}, suspension=lambda: SimpleNamespace(suspended=suspended))
        suspended = set()
        feedback.observe(dag)
        self.assertFalse(feedback.due(-1))
        review = feedback.snapshot()
        suspended.add('a')
        feedback.observe(dag)
        feedback.apply(p, review, set(), dag)  # loss while reasoning is not acknowledged
        self.assertTrue(feedback.due(-1))
        feedback.apply(p, feedback.snapshot(), set(), dag)
        feedback.observe(dag)
        self.assertFalse(feedback.due(-1))
        suspended.clear()
        feedback.observe(dag)
        dag.lemmas.clear()
        feedback.observe(dag)
        self.assertTrue(feedback.due(-1))

    def test_context_priority_and_omissions(self):
        p = Plan.parse(proposal(important=['important']))
        feedback = PlanningState(active=p)
        feedback.record('current', p.id)
        feedback.record('late', self.q.id)
        dag = SimpleNamespace(lemmas={k: {'statement': k} for k in ('current', 'late', 'important', 'extra')})
        win = strategies.for_planning(self.ctx, dag, set(), '', feedback.snapshot())
        self.assertEqual(win.shown(dag, ()), ['current', 'important', 'late'])
        self.ctx.settings.strategy = 'recent'
        win = strategies.for_planning(self.ctx, dag, set(), '', feedback.snapshot())
        sizes = win.sizes()
        for expected in [['current', 'important', 'late'], ['current', 'important'], ['current']]:
            sizes = win.smaller(sizes)
            self.assertEqual(win.shown(dag, (), sizes), expected)
        self.ctx.loop.window_override = sizes
        shown = set()
        view = json.loads(prompts.planning_view(self.ctx, dag, set(), shown))
        self.assertEqual(view['important_lemmas_omitted'], 1)
        self.assertEqual(shown, {'current'})
        feedback.apply(p, feedback.snapshot(), shown, self.ctx.dag)
        self.assertEqual(feedback.unreviewed, {'late': self.q.id})

    def test_tools(self):
        state = self.state()
        state.plan_store.publish({}, self.p)
        child = Plan.parse({**proposal('Child'), 'parents': [self.p.id]})
        state.plan_store.publish({'a': self.p.id, 'b': self.p.id}, child)
        graph = state.plan_store.load()
        offered = tools.offered(self.ctx, tools.Call('planner', plans=graph, lemmas={'a': {}}))
        self.assertIsNone(tools.offered(self.ctx, tools.Call('lemma_generator', plans=graph)))
        self.assertEqual(json.loads(offered.run('search_plans', {'query': 'Child'}))['plans'][0]['id'], child.id)
        self.assertEqual(json.loads(offered.run('list_plans', {'id': child.id}))['plans'][0]['id'], self.p.id)
        page = json.loads(offered.run('lookup_plan', {'id': self.p.id, 'limit': 1}))
        self.assertEqual(page['children'][0]['id'], child.id)
        page = json.loads(offered.run('lookup_plan', {'id': self.p.id, 'offset': page['next_offset']}))
        self.assertEqual(page['results'], ['a', 'b'])
        self.assertEqual(page['unavailable'], ['b'])
        self.assertTrue(offered.run('lookup_plan', {'id': child.id[:8]}).startswith('error:'))
        self.assertEqual(offered.run('list_plans', {}, budget=1), tools.NO_ROOM)

    def test_independence(self):
        run = checkpoint.Run('123', self.cp.parent, -1, True)
        configure = checkpoint.configure_planning
        self.ctx.run.independent = True
        self.state().write_checkpoint()
        with self.assertRaises(checkpoint.RunError):
            configure(self.ctx, run, False, False)
        configure(self.ctx, run, True, False)
        self.assertTrue(self.ctx.run.independent)
        configure(self.ctx, run, False, True)
        self.assertFalse(json.loads(self.cp.read_text())['planning']['independent'])
        with self.assertRaises(checkpoint.RunError):
            configure(self.ctx, run, True, False)
        self.cp.write_text('{"version":3}')
        with self.assertRaises(checkpoint.RunError):
            configure(self.ctx, run, False, False)

    def test_upgrade(self):
        plan = {'plan_summary': 'private', 'priorities': ['step']}
        self.cp.write_text(json.dumps({'version': 2, 'loops': {'loop-0': {'iterations_used': 2}}, 'plan': plan}))
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        state = self.state()
        state.apply_checkpoint(cp)
        self.assertEqual(state.feedback.legacy, plan)
        self.assertEqual(state.iterations_used('loop-0'), 2)
        self.assertTrue(state.feedback.due(-1))
        state.write_checkpoint()
        self.assertEqual(json.loads(self.cp.read_text())['version'], 3)
        self.assertFalse((self.root / 'plans').exists())

    def test_commit_recovery(self):
        state = self.state()
        state.feedback.active = self.p
        state.plan_store.publish({}, self.p)
        lid = 'alice/123/aaaaaa'
        cand = {'id': lid, 'statement': '1 = 1', 'origin_plan': self.p.id}
        state.buffer.fill([cand])
        node = {'statement': cand['statement'], 'proof': 'Reflexivity.'}
        # Simulate stopping after the DAG write but before the post-commit checkpoint.
        with patch.object(state, 'write_checkpoint', return_value=False), \
                patch.object(state.plan_store, 'load', side_effect=AssertionError):
            state.add_lemma(lid, node, _verified_hash(self.ctx.dag, node), origin=self.p.id)
        self.assertNotIn('origin_plan', self.ctx.dag.lemmas[lid])
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        recovered = self.state()
        recovered.apply_checkpoint(cp)
        self.assertEqual(recovered.feedback.unreviewed, {lid: self.p.id})
        self.assertEqual(recovered.feedback.unpublished, {lid: self.p.id})
        recovered.write_checkpoint()
        recovered.publish_results()
        # Crash after appending the results but before clearing the pending publication.
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        recovered = self.state()
        recovered.apply_checkpoint(cp)
        self.assertEqual(recovered.feedback.unpublished, {})
        self.assertEqual(recovered.feedback.unreviewed, {lid: self.p.id})

    @patch('proofs.loops.prompts._prompt_tokens', return_value=100)
    def test_concurrent_review(self, _tokens):
        state = self.state()
        state.plan_store.publish({}, self.p)
        state.feedback.active = self.p
        ready, release = Event(), Event()

        def respond(*args, **kwargs):
            ready.set()
            self.assertTrue(release.wait(5))
            return json.dumps({'action': 'keep_current_plan'}), '', None

        with ThreadPoolExecutor(1) as pool, patch.object(parallel, 'reason', side_effect=respond):
            task = pool.submit(parallel._plan_round, self.ctx, state, False, 'review', 'C', '', 0)
            self.assertTrue(ready.wait(5))
            lid = 'alice/123/abcdef'
            state.buffer.fill([{'id': lid, 'statement': '1 = 1', 'origin_plan': self.p.id}])
            node = {'statement': '1 = 1', 'proof': 'Reflexivity.'}
            state.add_lemma(lid, node, _verified_hash(self.ctx.dag, node), origin=self.p.id)
            release.set()
            self.assertTrue(task.result(timeout=5))
        self.assertTrue(state.feedback.due(1))
        self.assertEqual(state.feedback.unreviewed, {lid: self.p.id})
        self.assertEqual(state.plan_store.load().results[self.p.id], {lid})

    def test_restore_flight_after_plan_change(self):
        state = self.state()
        for plan in (self.p, self.q):
            state.plan_store.publish({}, plan)
        state.feedback.active = self.q
        state.set_in_flight('loop-0', {'lemma_id': 'L1', 'origin_plan': self.p.id,
                                       'target': {'statement': 'revised'}, 'attempt': 2})
        state.write_checkpoint()
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        recovered = self.state()
        recovered.apply_checkpoint(cp)
        self.assertEqual(recovered.plan, self.q)
        self.assertEqual(recovered.take_in_flight('loop-0')['origin_plan'], self.p.id)

    def test_superseded_and_failed_publication(self):
        state = self.state()
        state.planning = True
        state.request_replan('different approach')
        self.assertFalse(state.install_plan(self.p, 0, state.feedback.snapshot(), set(), True, 'mock'))
        self.assertFalse((self.root / 'plans').exists())
        state.feedback.record('a', self.p.id)
        with patch.object(state.plan_store, 'publish', side_effect=OSError('disk full')), \
                self.assertRaises(checkpoint.RunError):
            state.publish_results()
        self.assertEqual(state.feedback.unpublished, {'a': self.p.id})

    @patch('proofs.loops.prompts._prompt_tokens', return_value=100)
    @patch('proofs.loops.parallel.reason')
    def test_generation_overlaps_replan(self, reason, _tokens):
        state = self.state()
        state.feedback.active = self.p
        state.plan_store.publish({}, self.p)

        def switch(*args, **kwargs):
            state.install_plan(self.q, 0, state.feedback.snapshot(), set(), True, 'mock')
            return json.dumps({'candidate_lemmas': [{'statement': 'one', 'origin_plan': 'bogus'}]}), '', None

        reason.side_effect = switch
        parallel._generate_round(self.ctx, state, False, 'generate', 'statement', '', 1, None)
        self.assertEqual(state.buffer.snapshot()[0]['lemma']['origin_plan'], self.p.id)
        self.assertEqual(state.plan, self.q)

    @patch('proofs.loops.prompts._prompt_tokens', return_value=100)
    def test_full_loop(self, _tokens):
        calls = []
        plans = []

        def respond(ctx, system, prompt, role, verbose, tools):
            calls.append(role)
            if role == 'planner':
                plans.append(prompt)
                answer = proposal() if len(plans) == 1 else {'action': 'keep_current_plan'}
            else:
                answer = {'candidate_lemmas': [{'statement': f'Statement {len(calls)}'}]}
            return json.dumps(answer), '', None

        def prove(ctx, **kwargs):
            target = kwargs['fresh_target']
            lid = target['id']
            node = {'statement': target['statement'], 'proof': 'mock proof'}
            kwargs['on_round']({'lemma_id': lid, 'target': target, 'attempt': 1})
            kwargs['on_proof'](lid, node, _verified_hash(ctx.dag, node))
            return {'lemma_id': lid, 'stopped': False, 'exhausted': False}

        self.ctx.settings.max_iterations = 2
        self.ctx.settings.replan_every = 1
        with patch.object(parallel, 'reason', side_effect=respond), \
                patch.object(parallel, 'run_proof_loop', side_effect=prove):
            parallel.run_parallel(self.ctx, 1, False)
        self.assertFalse(self.ctx.run.failed, self.ctx.ui.log.call_args_list)
        self.assertEqual(len(plans), 2)
        self.assertIn(self.p.id, plans[1])
        self.assertIn('current_plan_progress', plans[1])
        self.assertIn('Statement 2', plans[1])
        self.assertEqual(len(self.ctx.dag.lemmas), 2)
        rows = [r for *_, r in streams.records(self.root / 'plans')]
        self.assertEqual([r['type'] for r in rows], ['plan', 'results', 'results'])
        end = json.loads(self.cp.read_text())['planning']
        self.assertEqual(len(end['unreviewed']), 1)
        self.assertEqual(end['unpublished'], {})
        self.assertIn('conjectures/*/checkpoints/', layout.GITIGNORE_RULES)
        self.assertNotIn('conjectures/*/plans/', layout.GITIGNORE_RULES)
