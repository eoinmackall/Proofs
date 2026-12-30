"""Strategic annotations, across real planning and proof snapshots."""
import json
from dataclasses import asdict
from unittest.mock import patch

from proofs import tools
from proofs.core import checkpoint, streams
from proofs.core.dag import _verified_hash, commit_lemma_to_dag, commit_reproof
from proofs.loops import parallel, prompts
from proofs.planning.decisions import PlanningDecision
from proofs.planning.graph import PlanGraph
from proofs.planning.obstructions import Assessment, DIRECT_LIMIT
from proofs.planning.records import Plan, _digest, annotation
from proofs.planning.state import PlanningState, validate_planning
from proofs.planning.storage import PlanStore
from tests.test_planning_run import PlanningCase, proposal


class ObstructionTests(PlanningCase):
    def setUp(self):
        super().setUp()
        self.lid = 'alice/123/abcdef'
        self.other = 'alice/123/654321'
        for lid, text in [(self.lid, 'If H then C.'), (self.other, 'K does not imply H.')]:
            node = {'statement': text, 'proof': 'The assumptions are incompatible.'}
            commit_lemma_to_dag(self.ctx, lid, node, _verified_hash(self.ctx.dag, node))
        self.s = self.state()
        self.store = self.s.plan_store
        self.store.publish({}, self.p)
        self.s.feedback.active = self.p
        self.bob = PlanStore(self.root, streams.Writer(self.root / 'plans', 'bob', '456', {}), False)
        self.raw = {'plan_id': self.p.id,
                    'explanation': 'H requires a lattice but the conditional proof rules out both lattices.',
                    'supports': [{'id': self.lid, 'role': 'Derives a contradiction', 'uses_proof': True}]}
        self.o = annotation({'type': 'obstruction', **self.raw}, self.ctx.dag)
        self.criticism = {'obstruction_id': self.o.id, 'explanation': 'The plan only requires K.'}
        self.c = annotation({'type': 'challenge', **self.criticism}, self.ctx.dag)

    def assessment(self, graph=None, suspended=(), lemmas=None):
        return Assessment(graph or self.store.load(), self.ctx.dag.lemmas if lemmas is None else lemmas,
                          suspended)

    def review(self, answer):
        def respond(ctx, system, prompt, role, verbose, tools):
            self.prompt = prompt
            reply = answer() if callable(answer) else answer
            return json.dumps(reply), '', None

        with patch.object(prompts, '_prompt_tokens', return_value=100), \
                patch.object(parallel, 'reason', side_effect=respond):
            return parallel._plan_round(self.ctx, self.s, False, 'review', 'C', '', self.s.plan_epoch)

    def keep(self):
        return {'action': 'keep_current_plan', 'obstruction_responses': [
            {'obstruction_id': oid, 'explanation': 'We can still settle the independent base case.'}
            for oid, _ in self.s.feedback.snapshot().obstructions]}

    def test_content_identity_and_stream_integrity(self):
        extra = {'id': self.other, 'role': 'Also necessary'}
        items = [*self.raw['supports'], extra]
        a, b = [annotation({'type': 'obstruction', **self.raw, 'supports': order}, self.ctx.dag)
                for order in (items, items[::-1])]
        self.assertEqual(a, b)
        self.assertNotEqual(a.id, self.o.id)
        self.assertEqual(self.assessment(suspended={self.other}).status(a), 'inactive')
        self.assertEqual(self.assessment(lemmas={}).status(a), 'inactive')
        self.bob.publish({}, model='one', annotations=(a,))
        self.store.publish({}, model='two', annotations=(b,))
        self.assertEqual(self.store.load().obstructions, {a.id: a})
        self.assertEqual(self.store.load().plans[self.p.id], self.p)
        self.bob.writer.append({'type': 'obstruction', 'version': 1, **asdict(a), 'explanation': 'altered'})
        self.assertEqual(self.store.load().obstructions, {a.id: a})
        self.assertIn('annotation content does not match its hash', self.ctx.ui.log.call_args.args[0])
        with self.assertRaisesRegex(streams.StreamError, 'hash'):
            self.bob.load()

    def test_legacy_hypothesis_preserves_identity_and_challenge_links(self):
        legacy = {'type': 'obstruction', **asdict(self.o), 'hypothesis': 'Legacy requirement'}
        del legacy['id']
        oid = _digest(legacy)
        self.store.writer.append({'id': oid, 'version': 1, **legacy})
        self.assertTrue(self.review({'action': 'keep_current_plan', 'challenges': [
            {**self.criticism, 'obstruction_id': oid}]}))
        graph = self.store.load()
        restored = graph.obstructions[oid]
        self.assertIn('Legacy requirement', restored.explanation)
        self.assertNotIn('hypothesis', asdict(restored))
        self.assertEqual(self.assessment(graph).status(restored), 'disputed')

    def test_visibility_out_of_order_search_and_removal(self):
        self.bob.publish({}, annotations=(self.c,))
        first = self.store.load()
        self.assertFalse(first.search('requires'))
        self.bob.publish({}, annotations=(self.o,))
        graph = self.store.load()
        self.assertEqual(graph.search('lattices'), [self.p.id])
        self.assertEqual(graph.search('requires'), [self.p.id])
        self.assertEqual(self.assessment(graph).status(self.o), 'disputed')
        self.assertNotIn(self.o.id, first.obstructions)
        private = PlanStore(self.root, self.store.writer, True).load()
        self.assertFalse(private.obstructions)
        self.assertFalse(private.challenges)
        self.assertFalse(private.search('lattices'))
        (self.bob.writer.directory / '000001.jsonl').unlink()
        self.assertFalse(self.store.load().obstructions)
        self.assertEqual(self.assessment(graph).status(self.o), 'disputed')

    def test_applicability_challenge_and_statement_or_proof_changes(self):
        supported = annotation({'type': 'challenge', **self.criticism,
                                'supports': [{'id': self.other, 'role': 'Counterexample'}]}, self.ctx.dag)
        self.store.publish({}, annotations=(self.o, supported))
        self.assertEqual(self.assessment().status(self.o), 'disputed')
        self.assertEqual(self.assessment(suspended={self.lid}).status(self.o), 'inactive')
        blocked = self.assessment(suspended={self.other})
        self.assertEqual(blocked.status(supported), 'inactive')
        self.assertEqual(blocked.status(self.o), 'active')
        self.assertEqual(blocked.view(supported)['unavailable'], [self.other])
        lemmas = dict(self.ctx.dag.lemmas)
        lemmas[self.other] = {**lemmas[self.other], 'statement_hash': 'a' * 64}
        self.assertEqual(self.assessment(lemmas=lemmas).status(self.o), 'active')
        lemmas[self.lid] = {**lemmas[self.lid], 'proof_hash': 'b' * 64}
        self.assertEqual(self.assessment(lemmas=lemmas).status(self.o), 'inactive')
        self.store.publish({}, annotations=(self.c,))
        self.assertEqual(self.assessment(suspended={self.other}).status(self.o), 'disputed')

    def test_plan_tools_and_ancestor_warning(self):
        child = Plan.parse({**proposal('Different route'), 'parents': [self.p.id]})
        self.store.publish({}, child, annotations=(self.o,))
        graph = self.store.load()
        dag = self.ctx.dag
        offered = tools.offered(self.ctx, tools.Call('planner', dag=dag, lemmas=dag.lemmas, plans=graph))
        self.assertFalse(any('obstruction' in name or 'challenge' in name for name in offered.names()))
        listed = json.loads(offered.run('list_plans', {}))['plans']
        self.assertEqual({p['id']: p['status'] for p in listed},
                         {self.p.id: 'obstructed', child.id: 'ancestor_obstructed'})
        self.assertEqual(json.loads(offered.run('search_plans', {'query': 'lattices'}))['plans'][0]['id'],
                         self.p.id)
        hit = json.loads(offered.run('lookup_plan', {'id': child.id, 'limit': 1}))
        self.assertEqual(hit['parents'][0]['id'], self.p.id)
        self.assertEqual(hit['next_offset'], 1)
        page = json.loads(offered.run('lookup_plan', {'id': child.id, 'offset': hit['next_offset']}))
        self.assertEqual(page['ancestor_obstructions'][0]['id'], self.o.id)
        self.assertNotIn('hypothesis', page['ancestor_obstructions'][0])
        self.assertTrue(self.review({'action': 'select_plan', 'id': child.id}))
        self.assertIn(self.o.id, self.prompt)
        self.assertFalse(self.s.feedback.due(-1))
        self.assertTrue(self.review({'action': 'keep_current_plan'}))
        self.assertIn('ancestor_obstructed', self.prompt)
        self.assertIn(self.o.id, self.prompt)
        self.bob.publish({}, annotations=(self.c,))
        self.assertEqual(self.assessment().plan_status(child.id), 'open')
        self.assertEqual(json.loads(offered.run('lookup_plan', {'id': self.p.id}))['status'], 'obstructed')
        fresh = tools.offered(self.ctx, tools.Call('planner', lemmas=dag.lemmas, plans=self.store.load()))
        detail = json.loads(fresh.run('lookup_plan', {'id': self.p.id}))
        self.assertEqual(detail['obstructions'][0]['status'], 'disputed')
        self.assertEqual(detail['challenges'][0]['obstruction_id'], self.o.id)

    def test_parents_precede_even_a_full_page_of_notes(self):
        child = Plan.parse({**proposal('Branch'), 'parents': [self.p.id]})
        notes = tuple(annotation({'type': 'obstruction', **self.raw, 'plan_id': child.id,
                                  'explanation': f'Problem {i}'}, self.ctx.dag) for i in range(22))
        self.store.publish({}, child, annotations=notes)
        offered = tools.offered(self.ctx, tools.Call('planner', lemmas=self.ctx.dag.lemmas,
                                                     plans=self.store.load()))
        page = json.loads(offered.run('lookup_plan', {'id': child.id}))
        self.assertEqual(page['parents'], [{'id': self.p.id, 'title': self.p.title}])
        self.assertEqual(len(page['obstructions']), 19)
        last = json.loads(offered.run('lookup_plan', {'id': child.id, 'offset': page['next_offset']}))
        self.assertEqual({n['id'] for n in page['obstructions'] + last['obstructions']}, {n.id for n in notes})

    def test_keep_needs_an_answer_for_every_shown_direct_obstruction(self):
        second = annotation({'type': 'obstruction', **self.raw, 'explanation': 'Another issue.'}, self.ctx.dag)
        self.store.publish({}, annotations=(self.o, second))
        self.s.request_replan('Reconsider')
        keep = {'action': 'keep_current_plan'}
        response = {'obstruction_id': second.id, 'explanation': 'The independent base case is still useful.'}
        for invalid in (keep, {'action': 'select_plan', 'id': self.p.id}, proposal(),
                        {**keep, 'challenges': [self.criticism]},
                        {**keep, 'obstruction_responses': [response, response]},
                        {**keep, 'challenges': [self.criticism], 'obstruction_responses': [
                            {**response, 'explanation': '  '}, {**response, 'obstruction_id': 'a' * 64}]}):
            with self.subTest(reply=invalid):
                self.assertFalse(self.review(invalid))
                self.assertTrue(self.s.feedback.due(-1))
                self.assertFalse(self.s.feedback.acknowledged)
                self.assertFalse(self.store.load().challenges)
                self.assertEqual(self.s.operator_note, 'Reconsider')
        self.assertTrue(self.review({**keep, 'challenges': [self.criticism], 'obstruction_responses': [response]}))
        self.assertEqual(self.assessment().status(self.o), 'disputed')
        self.assertEqual(self.assessment().status(second), 'active')
        self.assertEqual(self.s.feedback.acknowledged, {second.id})
        self.assertFalse(self.s.feedback.due(-1))
        self.assertNotIn(response['explanation'], self.cp.read_text())
        self.assertNotIn(response['explanation'], (self.store.writer.directory / '000001.jsonl').read_text())

    @patch.object(parallel, 'STEERING_RETRY_DELAY', 0)
    @patch.object(prompts, '_prompt_tokens', return_value=100)
    def test_rejection_feedback_and_pause_until_new_evidence(self, _tokens):
        second = annotation({'type': 'obstruction', **self.raw, 'explanation': 'Another issue.'}, self.ctx.dag)
        self.store.publish({}, annotations=(self.o, second))
        self.s.request_replan('Reconsider')
        reply = {'action': 'keep_current_plan', 'challenges': [self.criticism]}
        with patch.object(parallel, 'reason', return_value=(json.dumps(reply), '', None)) as reason:
            for _ in range(3):
                task, args = self.s.next_task('loop-0', False, False)
                self.assertEqual(task, 'plan')
                parallel._run_plan(self.ctx, self.s, False, {'planner_sys': 'review', 'plan_axiom_block': ''},
                                   'C', *args)
        prompts_sent = [call.args[2] for call in reason.call_args_list]
        self.assertEqual(len(set(prompts_sent)), 3)
        self.assertNotIn('Previous planner decision rejected', prompts_sent[0])
        for prompt in prompts_sent[1:]:
            correction = next(line for line in prompt.splitlines() if 'Previous planner decision rejected' in line)
            self.assertIn('unanswered direct obstructions', correction)
            self.assertIn(second.id, correction)
            self.assertNotIn(self.o.id, correction)
            self.assertIn('Reconsider', prompt)
        self.assertEqual(self.s.plan, self.p)
        self.assertTrue(self.s.feedback.due(-1))  # paused, not accepted
        self.assertFalse(self.s.feedback.acknowledged)
        self.assertFalse(self.store.load().challenges)
        self.assertEqual(self.s.operator_note, 'Reconsider')
        self.assertEqual(self.s.next_task('loop-0', False, False)[0], 'generate')
        self.s.end_generating('loop-0')
        self.s.buffer.fill([{'id': 'candidate', 'statement': 'K'}])
        self.s.record_rejection('other', 'Rejected')
        self.assertEqual(self.s.next_task('loop-0', False, False)[0], 'generate')
        self.s.end_generating('loop-0')
        node = {'statement': 'K does not imply H.', 'proof': 'New evidence.'}
        commit_reproof(self.ctx, self.other, node, _verified_hash(self.ctx.dag, node))
        self.s.check_dag()
        self.assertEqual(self.s.next_task('loop-0', False, False)[0], 'plan')
        self.assertTrue(self.review(self.keep))
        self.assertIn('Previous planner decision rejected', self.prompt)
        self.assertFalse(self.s.feedback.due(-1))
        self.assertTrue(self.review(self.keep))
        self.assertNotIn('Previous planner decision rejected', self.prompt)

    @patch.object(parallel, 'STEERING_RETRY_DELAY', 0)
    def test_operator_replan_lifts_rejection_pause(self):
        self.store.publish({}, annotations=(self.o,))
        self.s.request_replan('Original note')
        for _ in range(3):
            task, (epoch, _) = self.s.next_task('loop-0', False, False)
            self.assertEqual(task, 'plan')
            self.assertFalse(self.review({'action': 'keep_current_plan'}))
            self.s.end_planning(epoch)
        self.s.request_replan('Try again')
        self.assertEqual(self.s.next_task('loop-0', False, False)[0], 'plan')
        self.assertTrue(self.review(self.keep))
        self.assertIn('Original note', self.prompt)
        self.assertIn('Try again', self.prompt)
        self.assertNotIn('Previous planner decision rejected', self.prompt)

    def test_adopting_a_directly_obstructed_plan_requires_its_own_response(self):
        self.store.publish({}, self.q, annotations=(self.o,))
        self.assertTrue(self.review({'action': 'select_plan', 'id': self.q.id}))
        adopt = {'action': 'select_plan', 'id': self.p.id}
        self.assertFalse(self.review(adopt))
        self.assertEqual(self.s.plan, self.q)
        self.assertTrue(self.review({**adopt, 'obstruction_responses': [self.criticism]}))
        self.assertEqual(self.s.feedback.acknowledged, {self.o.id})
        self.assertFalse(self.s.feedback.due(-1))

    def test_stale_challenge_cannot_authorise_continuation(self):
        self.store.publish({}, annotations=(self.o,))

        def repair():
            node = {'statement': 'K does not imply H.', 'proof': 'Different proof.'}
            commit_reproof(self.ctx, self.other, node, _verified_hash(self.ctx.dag, node))
            return {'action': 'keep_current_plan', 'challenges': [{**self.criticism, 'supports': [
                {'id': self.other, 'role': 'Alternative argument', 'uses_proof': True}]}]}

        self.assertFalse(self.review(repair))
        self.assertTrue(self.s.feedback.due(-1))
        self.assertFalse(self.store.load().challenges)
        self.assertFalse(self.s.feedback.acknowledged)

    def test_final_answers_only_dedup_and_independent_validation(self):
        bad = [None, {}, {**self.raw, 'supports': []}, {**self.raw, 'plan_id': '1' * 64},
               {**self.raw, 'supports': [{'id': 'missing', 'role': 'bad'}]}]
        answer = {**proposal('Decomposition'), 'obstructions': [*bad, self.raw, self.raw],
                  'challenges': [self.criticism]}
        self.assertTrue(self.review(answer))
        self.assertEqual(self.s.plan, self.q)
        self.assertEqual(self.store.load().obstructions, {self.o.id: self.o})
        self.assertFalse(self.store.load().challenges)  # not visible when proposed
        self.assertTrue(self.review({'action': 'select_plan', 'id': self.p.id,
                                     'obstructions': [self.raw], 'challenges': [self.criticism]}))
        self.assertTrue(self.review({'action': 'keep_current_plan', 'challenges': [self.criticism]}))
        self.assertEqual(self.store.load().challenges, {self.c.id: self.c})
        rows = [row['type'] for *_, row in streams.records(self.root / 'plans')]
        self.assertEqual(rows, ['plan', 'plan', 'obstruction', 'challenge'])
        self.assertFalse(self.s.feedback.due(-1))
        with self.assertRaises(ValueError):
            PlanningDecision.parse({'action': 'bad', 'obstructions': [self.raw]},
                                   self.store.load(), self.p, self.ctx.dag, self.fail)

    def test_recheck_under_publication_lock_does_not_repin(self):
        def repair():
            node = {'statement': 'If H then C.', 'proof': 'A direct argument.'}
            commit_reproof(self.ctx, self.lid, node, _verified_hash(self.ctx.dag, node))
            statement = {**self.raw, 'supports': [{'id': self.lid, 'role': 'Statement only'}]}
            return {'action': 'keep_current_plan', 'obstructions': [self.raw, statement]}

        self.assertTrue(self.review(repair))
        notes = self.store.load().obstructions
        self.assertEqual(len(notes), 1)
        self.assertNotIn(self.o.id, notes)
        self.assertIsNone(next(iter(notes.values())).supports[0].proof_hash)
        self.assertEqual(self.s.feedback.acknowledged, set(notes))
        self.assertFalse(self.s.feedback.due(-1))

    def test_superseded_failed_and_stopped_reviews_publish_nothing(self):
        answer = {'action': 'keep_current_plan', 'obstructions': [self.raw]}
        self.s.planning = True

        def supersede():
            self.s.request_replan('Change direction')
            return answer

        self.assertFalse(self.review(supersede))
        self.assertFalse(self.review({'action': 'select_plan', 'id': 'bad', 'obstructions': [self.raw]}))
        with patch.object(prompts, '_prompt_tokens', return_value=100), \
                patch.object(parallel, 'reason', return_value=(json.dumps(answer), 'ceiling', None)):
            self.assertFalse(parallel._plan_round(self.ctx, self.s, False, 'review', 'C', '', self.s.plan_epoch))
        self.s.request_stop()
        self.assertFalse(self.review(answer))
        self.assertFalse(self.store.load().obstructions)

    def test_generator_has_progress_but_no_annotation_context(self):
        self.store.publish({}, annotations=(self.o,))
        self.assertTrue(self.review(self.keep))

        def generate(ctx, system, prompt, role, verbose, tools):
            self.assertIn(self.p.id, prompt)
            self.assertNotIn(self.o.id, prompt)
            self.assertNotIn(self.o.explanation, prompt)
            self.assertNotIn('obstruct', prompt)
            self.assertNotIn('lookup_plan', tools.names())
            return json.dumps({'candidate_lemmas': [{'statement': 'A candidate'}]}), '', None

        with (patch.object(self.s.feedback, 'snapshot', side_effect=AssertionError('planner context')),
              patch.object(prompts, '_prompt_tokens', return_value=100),
              patch.object(parallel, 'reason', side_effect=generate)):
            parallel._generate_round(self.ctx, self.s, False, 'generate', 'C', '', 1, None)
        self.assertEqual(self.s.buffer.snapshot()[0]['lemma']['origin_plan'], self.p.id)

    def test_transiently_missing_foreign_plan_does_not_stop_task_selection(self):
        self.bob.publish({}, self.q)
        self.assertTrue(self.review({'action': 'select_plan', 'id': self.q.id}))
        old = self.s.feedback.graph
        path = self.bob.writer.directory / '000001.jsonl'
        away = path.rename(path.with_suffix('.tmp'))
        with patch.object(self.store, 'load', side_effect=AssertionError('task read plan streams')):
            self.assertEqual(self.s.next_task('loop-0', False, False)[0], 'generate')
            self.s.end_generating('loop-0')
        self.assertIs(self.s.feedback.graph, old)
        with self.assertRaisesRegex(checkpoint.RunError, 'Active plan'):
            self.review({'action': 'keep_current_plan'})
        self.assertIs(self.s.feedback.graph, old)
        away.rename(path)

        def disappear_during_review():
            path.rename(away)
            return {'action': 'keep_current_plan'}

        with self.assertRaisesRegex(checkpoint.RunError, 'Active plan'):
            self.review(disappear_during_review)
        away.rename(path)
        self.assertTrue(self.review({'action': 'keep_current_plan'}))

    def test_once_per_period_across_resume_and_plan_only_pulls(self):
        self.ctx.settings.replan_every = -1
        self.s.buffer.fill([{'id': 'candidate', 'origin_plan': self.p.id, 'statement': 'K'}])
        self.bob.publish({}, annotations=(self.o,))
        # A plan-only pull is discovered at a planning boundary, not by
        # workers picking up their next task.
        self.assertFalse(self.s.feedback.due(-1))
        self.s.request_replan('Check for new notes')
        task, (epoch, _) = self.s.next_task('loop-0', False, False)
        self.assertEqual(task, 'plan')
        self.assertEqual(epoch, self.s.plan_epoch)
        self.assertTrue(self.review(self.keep))
        self.assertIn(self.o.id, self.prompt)
        self.assertFalse(self.s.feedback.due(-1))
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        self.assertEqual(cp['planning']['acknowledged_obstructions'], [self.o.id])
        self.s = self.state()
        self.s.apply_checkpoint(cp)
        self.assertEqual(self.s.buffer.snapshot()[0]['lemma']['id'], 'candidate')
        self.assertFalse(self.s.feedback.due(-1))
        self.store.publish({}, annotations=(self.c,))
        self.assertTrue(self.review({'action': 'keep_current_plan'}))
        self.assertFalse(self.s.feedback.acknowledged)
        self.assertFalse(self.s.feedback.due(-1))
        path = self.store.writer.directory / '000001.jsonl'
        path.write_bytes(b''.join(path.read_bytes().splitlines(keepends=True)[:-1]))
        self.assertFalse(self.review({'action': 'keep_current_plan'}))
        self.assertTrue(self.s.feedback.due(-1))
        with self.assertRaises(ValueError):
            validate_planning({**cp['planning'], 'acknowledged_obstructions': ['bad']})

    def test_repair_can_activate_then_deactivate_a_warning_without_plan_io(self):
        supported = annotation({'type': 'challenge', **self.criticism, 'supports': [
            {'id': self.other, 'role': 'Alternative argument', 'uses_proof': True}]}, self.ctx.dag)
        self.store.publish({}, annotations=(self.o, supported))
        self.assertTrue(self.review({'action': 'keep_current_plan'}))
        self.assertFalse(self.s.feedback.due(-1))
        self.assertIn(self.criticism['explanation'], self.prompt)

        def repair(lid):
            node = {'statement': self.ctx.dag.lemmas[lid]['statement'], 'proof': 'Different proof.'}
            with patch.object(self.store, 'load', side_effect=AssertionError('unexpected plan read')):
                commit_reproof(self.ctx, lid, node, _verified_hash(self.ctx.dag, node))
                self.s.check_dag()

        repair(self.other)
        self.assertTrue(self.s.feedback.due(-1))
        self.assertTrue(self.review(self.keep))
        self.assertEqual(self.s.feedback.acknowledged, {self.o.id})
        repair(self.lid)
        self.assertFalse(self.s.feedback.acknowledged)
        self.assertFalse(self.s.feedback.due(-1))

    def test_reworded_obstructions_do_not_schedule_their_own_review(self):
        self.store.publish({}, annotations=(self.o,))
        for i in range(5):
            def reword():
                return {**self.keep(), 'obstructions': [{**self.raw, 'explanation': f'Another wording {i}'}]}

            self.assertTrue(self.review(reword))
            active = self.assessment().active(self.p.id)
            self.assertEqual(len(active), i + 2)
            self.assertEqual(self.s.feedback.acknowledged, active)
            self.assertFalse(self.s.feedback.due(-1))
        cp, _ = checkpoint.load_checkpoint(self.ctx, ['loop-0'])
        resumed = self.state()
        resumed.apply_checkpoint(cp)
        self.assertFalse(resumed.feedback.due(-1))
        self.assertEqual(resumed.feedback.acknowledged, active)

    def test_concurrent_warning_needs_its_own_review(self):
        def incoming():
            self.bob.publish({}, annotations=(self.o,))
            return {'action': 'keep_current_plan', 'obstructions': [
                self.raw, {**self.raw, 'explanation': 'My own warning.'}]}

        self.assertTrue(self.review(incoming))
        self.assertNotIn(self.o.id, self.prompt)
        self.assertEqual(self.s.feedback.acknowledged, set(self.store.load().obstructions) - {self.o.id})
        self.assertTrue(self.s.feedback.due(-1))
        self.assertTrue(self.review(self.keep))
        self.assertIn(self.o.id, self.prompt)
        self.assertFalse(self.s.feedback.due(-1))

    def test_challenge_target_must_still_exist_on_publication(self):
        self.bob.publish({}, annotations=(self.o,))

        def withdraw():
            (self.bob.writer.directory / '000001.jsonl').unlink()
            return {**proposal('Decomposition'), 'challenges': [self.criticism]}

        self.assertTrue(self.review(withdraw))
        self.assertEqual(self.s.plan, self.q)
        self.assertFalse(self.store.load().challenges)

    def test_activations_during_review_and_bounded_prompt(self):
        graph = PlanGraph()
        graph.add(self.p, '')
        graph.annotate(self.o)
        state = PlanningState(active=self.p, graph=graph)
        state.observe(self.ctx.dag)
        old = state.snapshot()
        contested = PlanGraph()
        contested.annotate(self.c)
        state.graph = graph.merged(contested)
        state.observe(self.ctx.dag)
        state.graph = graph
        state.apply(self.p, old, set(), self.ctx.dag, frozenset({self.o.id}))
        self.assertTrue(state.due(-1))  # same hash but another applicability period
        notes = tuple(annotation({'type': 'obstruction', **self.raw, 'explanation': f'Problem {i}'}, self.ctx.dag)
                      for i in range(DIRECT_LIMIT + 1))
        self.store.publish({}, annotations=notes)
        self.assertTrue(self.review(self.keep))
        self.assertIn('obstructions_omitted', self.prompt)
        self.assertEqual(len(self.s.feedback.acknowledged), DIRECT_LIMIT)
        self.assertTrue(self.s.feedback.due(-1))
        self.assertTrue(self.review(self.keep))
        self.assertFalse(self.s.feedback.due(-1))
        self.assertEqual(self.s.feedback.acknowledged, {n.id for n in notes})
