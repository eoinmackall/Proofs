"""Citation rechecks in proofs run, with real checkpoints and evidence streams."""
import io
from contextlib import redirect_stdout
from unittest.mock import patch

from proofs.core.dag import _verified_hash
from proofs.loops import parallel, verify
from proofs.ui.plain import PlainUI
from tests.test_planning_run import PlanningCase


ACCEPT = ('{"decision":"accept"}', '', None)
EXHAUSTED = ('', 'ceiling', {'answer': 'unfinished'})


class CitationCheckTests(PlanningCase):
    first, second, parent = 'alice/123/aaaaaa', 'alice/123/bbbbbb', 'alice/123/cccccc'

    def context(self):
        ctx = super().context()
        ctx.models.for_role.return_value.requested = 'mock'
        ctx.settings.citation_recheck_base = 1
        ctx.settings.max_iterations = 1
        return ctx

    def setUp(self):
        super().setUp()
        state = self.state()
        for lid, text in [(self.first, '1 = 1'), (self.second, '2 = 2')]:
            node = {'statement': text, 'proof': 'Reflexivity.'}
            state.add_lemma(lid, node, _verified_hash(self.ctx.dag, node))
        # Start at the new proof's own verifiers. No planner or prover needed.
        state.begin_lemma('loop-0')
        state.set_in_flight('loop-0', {
            'lemma_id': self.parent, 'target': {'statement': '1 = 1 and 2 = 2'},
            'attempt': 1, 'stage': 'verify',
            'result': {'result': 'By conjunction.', 'cited_lemmas': [self.first, self.second]},
        })
        state.write_checkpoint()

    def run_reviews(self, replies, *, verbose=True):
        with patch('proofs.loops.verifiers.reason', side_effect=replies) as reason:
            parallel.run_parallel(self.ctx, 1, verbose=verbose)
        self.assertFalse(self.ctx.run.failed, self.ctx.ui.log.call_args_list)
        return [call.args[3] for call in reason.call_args_list]

    def test_exhaustion_skips_only_that_citation(self):
        original = [c for c in self.ctx.dag.certificates if c['lemma_id'] == self.first]
        self.run_reviews([ACCEPT] * 5 + [EXHAUSTED] + [ACCEPT] * 3)
        dag = self.ctx.dag
        self.assertEqual([c for c in dag.certificates if c['lemma_id'] == self.first], original)
        self.assertFalse(dag.refutations)
        self.assertEqual(dag.lemmas[self.second]['verified_count'], 2)
        self.assertEqual(dag.lemmas[self.parent]['verified_count'], 1)
        self.assertFalse(dag.suspension().suspended)
        logs = [call.args[0] for call in self.ctx.ui.log.call_args_list]
        self.assertTrue(any(self.first in line and 'verifier_3 exhausted' in line for line in logs))
        self.assertFalse(any('Re-run once the server' in line for line in logs))

    def test_quiet_run_does_not_print_skipped_rechecks(self):
        self.ctx.ui.log.side_effect = PlainUI().log
        with redirect_stdout(io.StringIO()) as output:
            self.run_reviews([ACCEPT] * 3 + [EXHAUSTED, EXHAUSTED], verbose=False)
        self.assertNotIn('Skipping inconclusive', output.getvalue())
        self.assertIn(self.parent, self.ctx.dag.lemmas)

    def test_stop_callback_alone_does_not_enable_citation_recheck_policy(self):
        dag = self.ctx.dag
        with patch('proofs.loops.verifiers.reason', return_value=('', 'unavailable', None)), \
                patch('proofs.loops.verify._wait_for_server', return_value=False) as wait:
            outcome, _ = verify.review_stored(
                self.ctx, dag, dag.axioms, self.first, 'Conjecture statement', {}, True, [],
                should_stop=lambda: False,
            )
        self.assertEqual(outcome, 'no_verdict')
        wait.assert_not_called()
        self.assertTrue(any(f'No verdict on {self.first}' in call.args[0]
                            for call in self.ctx.ui.log.call_args_list))

    def test_outage_retries_and_final_inconclusive_check_allows_commit(self):
        outage = ('', 'unavailable', None)
        with patch('proofs.loops.verify._wait_for_server', return_value=True) as wait:
            self.run_reviews([ACCEPT] * 3 + [outage] + [ACCEPT] * 3 + [EXHAUSTED])
        wait.assert_called_once()
        self.assertEqual(self.ctx.dag.lemmas[self.first]['verified_count'], 2)
        self.assertEqual(self.ctx.dag.lemmas[self.second]['verified_count'], 1)
        self.assertIn(self.parent, self.ctx.dag.lemmas)

    def test_resume_repeats_inconclusive_check_but_keeps_interrupted_progress(self):
        def replies():
            yield from [ACCEPT] * 3  # the parent
            before = self.cp.read_bytes()
            yield from [ACCEPT, ACCEPT, EXHAUSTED]  # first citation
            self.assertEqual(self.cp.read_bytes(), before)
            self.ctx.run.parallel.request_stop()  # stop as the second's first verdict arrives
            yield ACCEPT

        self.run_reviews(replies())
        self.assertNotIn(self.parent, self.ctx.dag.lemmas)
        self.ctx = self.context()
        self.assertEqual(self.run_reviews([ACCEPT] * 5),
                         ['verifier_1', 'verifier_2', 'verifier_3', 'verifier_2', 'verifier_3'])
        self.assertEqual(self.ctx.dag.lemmas[self.first]['verified_count'], 2)
        self.assertEqual(self.ctx.dag.lemmas[self.second]['verified_count'], 2)
        self.assertIn(self.parent, self.ctx.dag.lemmas)

    def test_later_rejection_still_refutes_the_citation(self):
        reject = ('{"decision":"reject","justification":"gap"}', '', None)
        self.run_reviews([ACCEPT] * 3 + [('', '', None), reject])
        dag = self.ctx.dag
        self.assertFalse(dag.refutations_for(self.first))
        self.assertEqual(len(dag.refutations_for(self.second)), 1)
        self.assertEqual(dag.suspension().suspended, {self.second, self.parent})
