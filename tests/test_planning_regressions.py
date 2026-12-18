"""Planning boundary regressions, with real streams, checkpoint and DAG snapshots."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from proofs import tools
from proofs.core import checkpoint, interrupts, streams
from proofs.core.dag import _verified_hash
from proofs.loops import parallel, prompts, proof, strategies
from proofs.planning.records import Plan
from proofs.planning.state import PlanningState
from tests.test_planning_run import PlanningCase, proposal


class RegressionTests(PlanningCase):
    def active(self):
        state = self.state()
        state.plan_store.publish({}, self.p)
        state.feedback.active = self.p
        return state

    def commit(self, state, lid='alice/123/abc123', text='1 = 1'):
        state.buffer.fill([{'id': lid, 'statement': text, 'origin_plan': self.p.id}])
        node = {'statement': text, 'proof': 'By reflexivity.'}
        state.add_lemma(lid, node, _verified_hash(self.ctx.dag, node), origin=self.p.id)
        return lid

    def review(self, state, answer):
        with patch('proofs.loops.prompts._prompt_tokens', return_value=100), \
                patch.object(parallel, 'reason', side_effect=answer):
            return parallel._plan_round(self.ctx, state, False, 'review', 'C', '', '', state.plan_epoch, '')

    def test_no_back_to_back_reviews(self):
        dag = SimpleNamespace(lemmas={'suspended': {}, 'new': {}, 'later': {}},
                              suspension=lambda: SimpleNamespace(suspended={'suspended'}))
        s = PlanningState(active=self.p)
        for lid in ('pruned', 'suspended'):
            s.record(lid, self.p.id)
        self.assertFalse(s.due(1, dag))
        self.assertNotIn('pruned', s.unreviewed)
        self.assertIn('pruned', s.unpublished)
        s.record('new', self.p.id)
        self.assertTrue(s.due(1, dag))
        s.apply(self.p, s.snapshot(), {'new'}, dag)
        self.assertFalse(s.due(1, dag))
        self.assertIn('suspended', s.unreviewed)
        s.record('later', self.p.id)
        self.assertFalse(s.due(2, dag))

    def test_omitted_results_and_concurrent_progress_on_resume(self):
        state = self.active()
        a = self.commit(state)
        review = state.feedback.snapshot()
        b = self.commit(state, 'alice/123/abc124', '2 = 2')
        state.install_plan(self.p, 0, review, set(), False, 'mock')
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        recovered = self.state()
        recovered.apply_checkpoint(cp)
        self.assertEqual(set(recovered.feedback.unreviewed), {a, b})
        self.assertEqual(recovered.feedback.since_review, {b})
        self.assertFalse(recovered.feedback.due(2))
        self.assertTrue(recovered.feedback.due(1))

    def test_crash_after_concurrent_publication_before_either_checkpoint(self):
        state = self.active()
        review = state.feedback.snapshot()
        # The pre-commit origin transaction is durable. Neither the proof
        # worker's nor the planner's subsequent checkpoint has landed yet.
        with patch.object(state, 'write_checkpoint', return_value=False):
            lid = self.commit(state)
            with self.assertRaises(checkpoint.RunError):
                state.install_plan(self.p, 0, review, set(), False, 'mock')
        self.assertIn(lid, state.plan_store.load().results[self.p.id])
        self.ctx = self.context()
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        recovered = self.state()
        recovered.apply_checkpoint(cp)
        self.assertTrue(recovered.feedback.due(1))
        self.assertIn(lid, recovered.feedback.unreviewed)
        self.assertFalse(recovered.feedback.unpublished)

    def test_reviewed_result_in_uncleared_slot_is_not_replayed(self):
        state = self.active()
        lid = self.commit(state)
        state.install_plan(self.p, 0, state.feedback.snapshot(), {lid}, False, 'mock')
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        recovered = self.state()
        recovered.apply_checkpoint(cp)
        self.assertFalse(recovered.feedback.unreviewed)
        self.assertFalse(recovered.feedback.due(1))

    def test_decisions_rechecked_after_model_call(self):
        state = self.active()
        lid = self.commit(state)
        state.request_replan('please review')

        def prune(*args, **kwargs):
            (self.root / 'dags/alice/123/000001.jsonl').unlink()
            return json.dumps(proposal('Stale', [lid])), '', None

        self.assertFalse(self.review(state, prune))
        self.assertEqual(state.plan, self.p)
        self.assertTrue(state.feedback.requested)
        self.assertEqual(state.plan_store.load().recent(), [self.p.id])
        self.assertNotIn('planner', self.ctx.loop.fitted)
        external = streams.Writer(self.root / 'plans', 'bob', 'run', {})
        path = external.append({'type': 'plan', 'version': 1, **self.q.view()})

        def remove(*args, **kwargs):
            path.unlink()
            return json.dumps({'action': 'select_plan', 'id': self.q.id}), '', None

        self.assertFalse(self.review(state, remove))
        self.assertEqual(state.plan, self.p)
        self.assertEqual(state.operator_note, 'please review')

    def test_historical_plan_can_be_selected_and_reassessed_once(self):
        state = self.active()
        old = Plan.parse(proposal('Historical', important=['missing']))
        state.plan_store.publish({}, old)
        self.assertTrue(self.review(state, lambda *a, **kw: (
            json.dumps({'action': 'select_plan', 'id': old.id}), '', None)))
        self.assertEqual(state.plan, old)
        self.assertTrue(state.feedback.due(-1))
        self.assertTrue(self.review(state, lambda *a, **kw: ('{"action":"keep_current_plan"}', '', None)))
        self.assertFalse(state.feedback.due(-1))
        self.assertEqual(len(state.plan_store.load().plans), 2)

    def test_snapshot_and_notification_match(self):
        state = self.active()
        p = Plan.parse(proposal(important=['vanished']))
        state.plan_store.publish({}, p)
        state.feedback.active = p  # simulate check_dag still waiting to run

        def keep(ctx, system, prompt, *args, **kwargs):
            self.assertIn('Lemma vanished is no longer available.', prompt)
            return '{"action":"keep_current_plan"}', '', None

        self.assertTrue(self.review(state, keep))
        self.assertFalse(state.feedback.due(-1))

    def test_citation_recovery_notifies_scheduler(self):
        state = self.active()
        lid = self.commit(state)
        dag = self.ctx.dag
        p = Plan.parse(proposal(important=[lid]))
        state.plan_store.publish({}, p)
        state.feedback.active = p
        self.ctx.run.parallel = state
        self.ctx.settings.checkpoint_interval = 0
        flight = {'lemma_id': 'alice/123/abcd00', 'checks': [{
            'outcome': 'rejected', 'check_id': '1' * 32, 'model': 'mock', 'justification': 'test',
            'lemma_id': lid, 'hash': dag.hash(lid), 'file': dag.lemmas[lid]['file']}]}
        proof._restore_failed(self.ctx, flight, 'test', False)
        self.assertIn(lid, self.ctx.dag.suspension().suspended)
        self.assertTrue(state.feedback.due(-1))
        self.assertEqual(json.loads(self.cp.read_text())['planning']['unavailable'], [lid])

    def test_operator_request_during_publication_follows_decision(self):
        state = self.active()
        self.ctx.settings.checkpoint_interval = 0
        state.planning = True
        started, release = Event(), Event()
        publish = state.plan_store.publish

        def wait(*args, **kwargs):
            started.set()
            self.assertTrue(release.wait(5))
            publish(*args, **kwargs)

        with ThreadPoolExecutor(2) as pool, patch.object(state.plan_store, 'publish', side_effect=wait):
            task = pool.submit(state.install_plan, self.q, 0, state.feedback.snapshot(), set(), True, 'mock')
            self.assertTrue(started.wait(5))
            request = pool.submit(state.request_replan, 'another direction')
            release.set()
            self.assertTrue(task.result(timeout=5))
            self.assertFalse(request.result(timeout=5))
        saved = json.loads(self.cp.read_text())['planning']
        self.assertEqual(saved['active_plan'], self.q.id)
        self.assertTrue(saved['requested'])
        self.assertEqual(saved['operator_note'], 'another direction')

    def test_operator_request_starts_checkpoint_timer(self):
        state = self.active()
        state.write_checkpoint()
        state.request_replan('new idea')
        self.assertIsNotNone(state._dirty_since)
        with patch.object(parallel.time, 'monotonic', return_value=state._dirty_since + 61):
            state.flush_checkpoint_if_due()
        self.assertEqual(json.loads(self.cp.read_text())['planning']['operator_note'], 'new idea')

    def test_resolved_checkpoint_deleted_after_publication(self):
        state = self.active()
        lid = self.commit(state)
        with patch.object(parallel, '_settled', return_value='proved'):
            parallel._finish_run(state)
        self.assertFalse(self.cp.exists())
        self.assertEqual(state.plan_store.load().results[self.p.id], {lid})

    def test_controlled_interrupt_flushes_results_without_reviewing(self):
        state = self.active()
        lid = self.commit(state)
        with self.assertRaises(SystemExit) as exc:
            interrupts.shutdown(self.ctx, [], state)
        self.assertEqual(exc.exception.code, 130)
        self.assertEqual(state.plan_store.load().results[self.p.id], {lid})
        saved = json.loads(self.cp.read_text())['planning']
        self.assertFalse(saved['unpublished'])
        self.assertIn(lid, saved['unreviewed'])

    def test_failed_interrupt_publication_stays_pending(self):
        state = self.active()
        lid = self.commit(state)
        with patch.object(state.plan_store, 'publish', side_effect=OSError('disk full')), \
                self.assertRaises(SystemExit):
            interrupts.shutdown(self.ctx, [], state)
        self.assertIn(lid, json.loads(self.cp.read_text())['planning']['unpublished'])

    def test_checkpoint_validation(self):
        for bad in [None, [], 'wrong', {'deferred': -1}, {'deferred': True},
                    {'unavailable': 'xyz'}, {'operator_note': None}, {'legacy': 1},
                    {'requested': 'false'}, {'since_review': ['unrelated']}]:
            with self.subTest(bad=bad):
                raw = {'version': 3, 'loops': {}}
                if bad is not None:
                    raw['planning'] = {'independent': False, **bad} if isinstance(bad, dict) else bad
                self.cp.write_text(json.dumps(raw))
                with self.assertRaises(checkpoint.RunError):
                    checkpoint.load_checkpoint(self.ctx, ['loop-0'])

    def test_bad_checkpoint_preserved(self):
        rid = '0' * 16
        bad = self.cp.parents[1] / rid / 'checkpoint.json'
        bad.parent.mkdir()
        for contents in ['{', '{"version":1}', '{"version":4}']:
            bad.write_text(contents)
            options = {'fresh': False, 'independent': False, 'make_dependent': False}
            with self.assertRaisesRegex(checkpoint.RunError, '--fresh'):
                checkpoint.start_run(self.ctx, self.root, resume=rid, **options)
            run = checkpoint.start_run(self.ctx, self.root, resume=None, **options)
            os.close(run.lock_fd)
            self.assertFalse(run.resumed)
            self.assertNotEqual(run.id, rid)
            self.assertEqual(bad.read_text(), contents)

    def test_retry_shares_room_across_lower_priorities(self):
        window = strategies.Window(
            (('current',), ('large', 'important'), ('late',), (), ('extra',), ('mine',)),
            planning=True, costs={'current': 10, 'large': 9, 'important': 5,
                                  'late': 4, 'extra': 3, 'mine': 1},
        )
        self.assertEqual(window.bounded(10).sizes(), (1, 1, 1, 0, 1, 1))
        # Current progress already fitted. Of the eight characters left,
        # the important statement takes five and the first extra takes three.
        fitted = window.bounded(10, retry=(1, 8))
        self.assertEqual(fitted.parts, (('current',), ('important',), (), (), ('extra',), ()))
        self.assertEqual(fitted.omitted, (0, 1, 1, 0, 0, 1))
        self.assertEqual(window.bounded(10, retry=(1, 0)).sizes(), (1, 0, 0, 0, 0, 0))

    def test_oversized_first_statement_and_newest_generator(self):
        state = self.active()
        self.ctx.models.for_role.return_value.ctx_budget = 4096
        ids = [f'lid{i}' for i in range(500)]
        dag = SimpleNamespace(lemmas={lid: {'statement': 'Short ' + lid} for lid in ids})
        dag.lemmas[ids[0]]['statement'] = 'x' * 12000
        dag.lemmas[ids[1]]['statement'] = 'x' * 11000
        for lid in ids:
            state.feedback.record(lid, self.p.id)
        review = state.feedback.snapshot()
        sizes = []

        def tokens(model, messages, *args, **kwargs):
            sizes.append(len(messages[1]['content']))
            return sizes[-1] // 4

        def fit(generator):
            shown = set()
            strategies.for_planning(self.ctx, dag, set(), '', review, generator=generator)
            with patch.object(prompts, '_prompt_tokens', side_effect=tokens):
                prompts._fit_prompt(self.ctx, 'planner', 'review',
                                    lambda: (prompts.planning_view(self.ctx, dag, set(), shown), None), False)
            return shown

        shown = fit(False)
        self.assertNotIn(ids[0], shown)
        self.assertNotIn(ids[1], shown)
        self.assertIn(ids[2], shown)
        self.assertIn(ids[-1], fit(True))
        self.assertLess(max(sizes), 30000)  # no full backlog sent to a tokenizer
        state.feedback.apply(self.p, review, shown, self.ctx.dag)
        self.assertIn(ids[0], state.feedback.unreviewed)
        self.assertFalse(state.feedback.due(5))

    def test_only_fallback_window_is_acknowledged(self):
        state = self.active()
        long_id = self.commit(state, text='long ' + 'x' * 12000)
        short_id = self.commit(state, 'alice/123/112233', '2 = 2')
        self.ctx.models.fallback.ctx_budget = 4096
        self.ctx.models.fallback.recorded.return_value = 'fallback'
        calls = []

        def tokens(model, messages, *args, **kwargs):
            return len(messages[1]['content']) // 4

        def respond(ctx, system, prompt, role, verbose, offered):
            calls.append(prompt)
            if len(calls) == 1:
                return '', 'unavailable', None
            self.assertIn('lookup_lemmas', offered.names())
            return '{"action":"keep_current_plan"}', '', None

        with patch.object(prompts, '_prompt_tokens', side_effect=tokens), \
                patch('proofs.loops.reasoning._reason', side_effect=respond):
            self.assertTrue(parallel._plan_round(self.ctx, state, False, 'review', 'C', '', '', 0, ''))
        self.assertIn(long_id, calls[0])
        self.assertNotIn(long_id, calls[1])
        self.assertIn(short_id, calls[1])
        self.assertEqual(state.feedback.unreviewed, {long_id: self.p.id})
        self.assertNotIn('planner', self.ctx.loop.fitted)

    def test_generator_remembers_recent_progress_after_keep(self):
        state = self.active()
        lid = self.commit(state)
        state.install_plan(self.p, 0, state.feedback.snapshot(), {lid}, False, 'mock')
        self.assertFalse(state.feedback.unreviewed)
        review = state.feedback.snapshot()
        strategies.for_planning(self.ctx, self.ctx.dag, set(), '', review, generator=True)
        view = json.loads(prompts.planning_view(self.ctx, self.ctx.dag, set()))
        self.assertEqual(view['recently_reviewed_results'][0]['id'], lid)

    def test_tool_hints_and_unavailable_are_unique(self):
        state = self.active()
        p = Plan.parse(proposal(important=['missing']))
        state.plan_store.publish({'missing': p.id}, p)
        offered = tools.offered(self.ctx, tools.Call('planner', plans=state.plan_store.load(), lemmas={}))
        self.assertNotIn('list_plans: list_plans:', offered.prompt_hints())
        self.assertTrue(offered.run('list_plans', {'depth': 3}).startswith('error:'))
        page = json.loads(offered.run('lookup_plan', {'id': p.id}))
        self.assertEqual(page['unavailable'], ['missing'])

    def test_no_plan_inventory_during_refresh_or_commit(self):
        state = self.active()
        self.ctx.run.parallel = state
        entries = streams.entries

        def inspect(path):
            self.assertNotIn('plans', Path(path).parts)
            return entries(path)

        with patch.object(streams, 'entries', side_effect=inspect):
            self.ctx.refresh()
            self.commit(state)
            self.ctx.refresh()
