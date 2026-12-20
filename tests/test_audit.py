"""Full verification through the CLI with real schedules, proofs and evidence.
Only the model replies and the command's environment are simulated.
"""
import io
import json
from contextlib import redirect_stderr
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch

from proofs.cli.main import main
from proofs.core import refutations
from proofs.core.context import Code
from proofs.core.dag import _verified_hash, commit_lemma_to_dag, commit_reproof
from proofs.loops.audit import _Audit
from proofs.loops.schedule import run_workers
from proofs.tools.run_code import computations, files
from tests.test_planning_run import PlanningCase


def reject(why):
    return json.dumps({'decision': 'reject', 'justification': why}), '', None


ACCEPT = ('{"decision":"accept"}', '', None)
REJECT = reject('missing case')
OUTAGE = ('', 'unavailable', None)
OTHER = ('{"status":"Other","result":"No proof.","cited_lemmas":[],"cited_axioms":[]}', '', None)
REVISE = ('{"action":"revise_statement","new_statement":"A weaker claim"}', '', None)
KEEP = ('{"action":"keep"}', '', None)


def target_id(prompt):
    return json.loads(prompt.split('Target lemma:\n')[1].split('\n\n')[0])['id']


def proof(*cited, text='Corrected proof.'):
    return json.dumps({'status': 'Proved', 'result': text,
                       'cited_lemmas': cited, 'cited_axioms': []}), '', None


class AuditTests(PlanningCase):
    a, b, c, d, target = (f'alice/123/{n:06x}' for n in range(5))

    def setUp(self):
        super().setUp()
        self.ctx.ui.scroll = None
        self.ctx.models.for_role.return_value.requested = 'mock'
        self.reviews = []
        self.prompts = []
        self.answers = {}
        self.enterContext(patch('proofs.cli.main.config.ensure_user_id', return_value='bob'))
        self.enterContext(patch('proofs.cli.main._command_ui', return_value=self.ctx.ui))
        self.enterContext(patch('proofs.loops.verify.open_fresh_run')).return_value.id = 'b' * 16
        self.connect = self.enterContext(patch('proofs.loops.models.connect', side_effect=self.backend))
        self.enterContext(patch('proofs.loops.prompts._prompt_tokens', return_value=100))
        self.enterContext(patch('proofs.loops.proof.agent_tools', return_value=None))
        self.verifiers = self.enterContext(patch('proofs.loops.verifiers.reason', side_effect=self.review))
        self.agents = self.enterContext(patch('proofs.loops.reasoning.reason', side_effect=[]))

    def backend(self, ctx, settings, flags, verbose, roles):
        self.audit_ctx = ctx
        ctx.models = self.ctx.models

    def add(self, lid, *cited):
        statement = 'Conjecture statement' if lid == self.target else f'Claim {lid}'
        node = {'statement': statement, 'proof': 'Stored proof.', 'cited_lemmas': list(cited)}
        commit_lemma_to_dag(self.ctx, lid, node, _verified_hash(self.ctx.dag, node))

    def review(self, ctx, system, prompt, role, verbose, tools):
        if role != 'verifier_1':
            return ACCEPT
        lid = target_id(prompt)
        self.reviews.append(lid)
        self.prompts.append(prompt)
        replies = self.answers.get(lid)
        return replies.pop(0) if replies else ACCEPT

    def command(self, *args, command='verify'):
        with self.assertRaises(SystemExit) as result:
            main([command, str(self.root), *args])
        self.ctx.refresh()
        return result.exception.code

    def audit(self, *args):
        return self.command('--lemma', self.target, '--full', '--repair', *args)

    def logs(self):
        return '\n'.join(call.args[0] for call in self.ctx.ui.log.call_args_list)

    def test_requires_full_and_opt_in_for_prover_flags(self):
        for args in (['--lemma', self.a, '--repair'], ['--uncertified', '--repair'],
                     ['--uncertified', '--full', '--repair'],
                     ['--lemma', self.a, '--full', '--max-proof-attempts', '1'],
                     ['--lemma', self.a, '--strategy', 'recent']):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                self.assertEqual(self.command(*args), 2)
        self.connect.assert_not_called()

    def test_plain_full_still_stops_on_first_rejection(self):
        self.add(self.a)
        self.add(self.target, self.a)
        self.answers[self.a] = [REJECT]
        self.assertEqual(self.command('--lemma', self.target, '--full'), 1)
        self.assertEqual(self.reviews, [self.a])
        self.assertTrue(self.ctx.dag.suspension().has(self.target))
        self.agents.assert_not_called()

    def test_reconsideration_dismisses_refutation_without_rewriting(self):
        self.add(self.a)
        self.add(self.target, self.a)
        self.answers[self.a] = [REJECT, ACCEPT]
        self.assertEqual(self.audit('--comments', 'target note'), 0, self.logs())
        self.agents.assert_not_called()
        self.assertEqual(self.reviews, [self.a, self.a, self.target])
        first, second, target = self.prompts
        self.assertNotIn('missing case', first)
        self.assertIn('missing case', second)
        self.assertNotIn('target note', second)
        self.assertIn('target note', target)
        self.assertFalse(self.ctx.dag.refutations)
        self.assertEqual(self.ctx.dag.proof(self.a), 'Stored proof.')
        self.assertIn('1 accepted on initial check; 1 on reconsideration', self.logs())
        self.assertIn('conjecture is proved', self.logs())

    def test_rejected_repeat_does_not_certify_or_dismiss_objections(self):
        self.add(self.target)
        before = list(self.ctx.dag.certificates)
        self.answers[self.target] = [REJECT, reject('bad induction'), reject('still missing')]
        self.agents.side_effect = [proof(text='Stored proof.')]
        self.assertEqual(self.audit('--max-proof-attempts', '1'), 1, self.logs())
        self.assertIn('missing case', self.prompts[-1])
        self.assertIn('bad induction', self.prompts[-1])
        self.assertEqual(self.ctx.dag.certificates, before)
        self.assertCountEqual([r['justification'] for _, r in self.ctx.dag.refutations_for(self.target)],
                              ['missing case', 'bad induction'])

    def test_plain_repair_repeat_sees_only_matching_objections(self):
        self.add(self.a)
        dag = self.ctx.dag
        for h, reason in [(dag.hash(self.a), 'original gap'), ('0' * 64, 'obsolete gap')]:
            refutations.record(self.root, self.a, h, 'carol', 'mock', 'reject', reason,
                               dag.lemmas[self.a]['file'])
        self.answers[self.a] = [REJECT, reject('still missing')]
        self.agents.side_effect = [proof(text='Stored proof.')]
        self.assertEqual(self.command('--lemma', self.a, '--max-proof-attempts', '1',
                                      command='repair'), 1, self.logs())
        initial, repeat = self.prompts
        self.assertIn('obsolete gap', initial)  # stored reviews still include stale objections
        self.assertNotIn('obsolete gap', repeat)
        self.assertIn('original gap', repeat)
        self.assertIn('missing case', repeat)
        self.assertEqual(self.ctx.dag.certificates, dag.certificates)
        self.assertEqual(len(self.ctx.dag.refutations_for(self.a)), 3)

    def test_same_text_with_different_cited_statement_is_a_new_argument(self):
        self.add(self.a)
        self.add(self.b)
        self.add(self.target, self.a)
        self.answers[self.target] = [REJECT, REJECT, ACCEPT]
        self.agents.side_effect = [proof(self.b, text='Stored proof.')]
        self.assertEqual(self.audit(), 0, self.logs())
        prompt = [p for p in self.prompts if target_id(p) == self.target][-1]
        self.assertIn(self.b, prompt)
        self.assertNotIn('Known refutations', prompt)
        self.assertFalse(self.ctx.dag.refutations)

    def test_repeat_can_be_accepted_but_does_not_dismiss_a_late_objection(self):
        self.add(self.target)
        self.answers[self.target] = [REJECT, REJECT, reject('try again'), ACCEPT]

        def replies():
            yield proof()
            dag = self.audit_ctx.dag
            refutations.record(self.root, self.target, dag.hash(self.target), 'carol', 'mock',
                               'reject', 'late gap', dag.lemmas[self.target]['file'])
            yield KEEP
            yield proof(text='Stored proof.')

        self.agents.side_effect = replies()
        self.assertEqual(self.audit(), 3, self.logs())
        for call in self.verifiers.call_args_list[-3:]:
            self.assertIn('missing case', call.args[2])
            self.assertIn('late gap', call.args[2])
        self.assertIn('word for word', self.logs())
        remaining, = self.ctx.dag.refutations_for(self.target)
        self.assertEqual(remaining[1]['justification'], 'late gap')

    def test_parallel_diamond_checks_shared_lemma_once_and_waits_for_both_branches(self):
        self.add(self.a)
        self.add(self.b, self.a)
        self.add(self.c, self.a)
        self.add(self.target, self.b, self.c)
        both = Barrier(2, timeout=5)

        def review(ctx, system, prompt, role, verbose, tools):
            if (role == 'verifier_1' and target_id(prompt) in (self.b, self.c)
                    and 'Known refutations' not in prompt):
                both.wait()
            return self.review(ctx, system, prompt, role, verbose, tools)

        self.verifiers.side_effect = review
        self.answers[self.b] = [REJECT, ACCEPT]
        self.assertEqual(self.audit('--parallel', '2', '--parallel-verifiers', '2'), 0, self.logs())
        self.assertEqual(self.reviews[0], self.a)
        self.assertCountEqual(self.reviews[1:-1], [self.b, self.b, self.c])
        self.assertEqual(self.reviews[-1], self.target)

    def concurrent_repair(self, *, dependency=None):
        """B rejects after A's candidate is written, and only finishes
        reconsideration once A's worker has returned to the scheduler."""
        self.add(self.a)
        self.add(self.b)
        self.add(self.c)
        if dependency == self.d:
            self.add(self.d, self.b)
        self.add(self.target, self.a, self.b, self.c)
        self.answers = {self.a: [REJECT, REJECT, ACCEPT], self.b: [REJECT, ACCEPT]}
        self.agents.side_effect = [proof(dependency or self.b)]
        candidate, suspended, returned = Event(), Event(), Event()
        work = _Audit.work

        def finish(audit, ctx, lid):
            try:
                work(audit, ctx, lid)
            finally:
                if lid == self.a:
                    returned.set()

        def review(ctx, system, prompt, role, verbose, tools):
            if role == 'verifier_1':
                lid = target_id(prompt)
                if lid == self.a and 'Corrected proof.' in prompt and not returned.is_set():
                    candidate.set()
                    self.assertTrue(suspended.wait(5))
                if lid == self.b:
                    if self.b not in self.reviews:
                        self.assertTrue(candidate.wait(5))
                    elif not suspended.is_set():
                        suspended.set()
                        self.assertTrue(returned.wait(5))
                        self.assertEqual(ctx.dag.proof(self.a), 'Stored proof.')
            return self.review(ctx, system, prompt, role, verbose, tools)

        self.enterContext(patch.object(_Audit, 'work', finish))
        self.verifiers.side_effect = review

    def test_parallel_repair_waits_for_reconsideration_without_rechecking(self):
        self.concurrent_repair()
        self.assertEqual(self.audit('--parallel', '2'), 0, self.logs())
        self.assertEqual(self.reviews, [self.a, self.a, self.b, self.a, self.b, self.c, self.target])
        self.assertEqual(self.agents.call_count, 1)
        self.assertEqual(self.ctx.dag.lemmas[self.a]['cited_lemmas'], [self.b])
        self.assertFalse(self.ctx.dag.refutations)

    def test_one_worker_can_yield_a_chain_of_pending_repairs(self):
        self.add(self.a)
        self.add(self.b)
        self.add(self.c)
        self.add(self.target, self.a, self.b, self.c)
        self.answers = {self.a: [REJECT, REJECT], self.b: [REJECT, REJECT]}
        self.agents.side_effect = [proof(self.b), proof(self.c)]
        self.assertEqual(self.audit(), 0, self.logs())
        self.assertEqual(self.reviews, [self.a] * 3 + [self.b] * 3 + [self.c, self.target])
        self.assertEqual(self.ctx.dag.lemmas[self.a]['cited_lemmas'], [self.b])
        self.assertEqual(self.ctx.dag.lemmas[self.b]['cited_lemmas'], [self.c])
        self.assertFalse(self.ctx.dag.refutations)

    def test_parallel_repair_through_new_dependency_survives_same_statement_reproof(self):
        self.concurrent_repair(dependency=self.d)
        self.answers[self.b] = [REJECT, REJECT]
        self.agents.side_effect = [proof(self.d), proof()]
        self.assertEqual(self.audit('--parallel', '2'), 0, self.logs())
        self.assertCountEqual(self.reviews, [self.a] * 3 + [self.b] * 3 + [self.d, self.c, self.target])
        self.assertEqual(self.reviews[-1], self.target)
        self.assertEqual(self.ctx.dag.lemmas[self.a]['cited_lemmas'], [self.d])
        self.assertEqual(self.ctx.dag.proof(self.b), 'Corrected proof.')
        self.assertFalse(self.ctx.dag.refutations)

    def test_parallel_repair_reworks_pending_candidate_if_dependency_restated(self):
        self.concurrent_repair()
        self.answers[self.a] = [reject('gap in A'), REJECT, ACCEPT, reject('gap reintroduced'), ACCEPT]
        self.answers[self.b] = [REJECT, reject('gap in B')]

        def replies():
            yield proof(self.b)
            yield OTHER
            yield REVISE
            yield proof()
            new, = self.audit_ctx.dag.lemmas.keys() - self.ctx.dag.lemmas.keys()
            yield KEEP
            yield proof(text='Stored proof.')  # repeats A's original, rejected argument
            yield KEEP
            yield proof(new)
            yield KEEP
            yield proof(self.a, new, self.c)

        self.agents.side_effect = replies()
        self.assertEqual(self.audit('--parallel', '2'), 0, self.logs())
        for call in self.agents.call_args_list[4:6]:  # opening reviser and prover
            self.assertIn('Corrected proof.', call.args[2])
            self.assertIn('A weaker claim', call.args[2])
            self.assertIn('gap in B', call.args[2])
            self.assertNotIn('gap in A', call.args[2])
        _, _, held, repeat, corrected = [p for p in self.prompts if target_id(p) == self.a]
        self.assertNotIn('Known refutations', held)
        self.assertIn('gap in A', repeat)
        self.assertIn('missing case', repeat)
        self.assertIn('gap reintroduced', self.agents.call_args_list[6].args[2])
        self.assertNotIn('Known refutations', corrected)
        new, = self.ctx.dag.lemmas[self.a]['cited_lemmas']
        self.assertEqual(self.ctx.dag.lemmas[new]['statement'], 'A weaker claim')
        self.assertEqual(self.ctx.dag.suspension().suspended, {self.b})

    def test_parallel_repair_can_hold_a_revised_statement(self):
        self.concurrent_repair()

        def replies():
            yield OTHER
            yield REVISE
            yield proof(self.b)
            yield KEEP
            new, = self.audit_ctx.dag.lemmas.keys() - self.ctx.dag.lemmas.keys()
            yield proof(new, self.b, self.c)

        self.agents.side_effect = replies()
        self.assertEqual(self.audit('--parallel', '2'), 0, self.logs())
        new = self.ctx.dag.lemmas[self.target]['cited_lemmas'][0]
        self.assertEqual(self.ctx.dag.lemmas[new]['statement'], 'A weaker claim')
        self.assertEqual(self.ctx.dag.lemmas[new]['cited_lemmas'], [self.b])
        self.assertEqual(self.ctx.dag.suspension().suspended, {self.a})

    def test_failed_dependency_blocks_pending_repair_but_not_independent_work(self):
        self.concurrent_repair()
        self.answers[self.b] = [REJECT, REJECT]
        self.agents.side_effect = [proof(self.b), OTHER]
        self.assertEqual(self.audit('--parallel', '2', '--max-proof-attempts', '1'), 1, self.logs())
        self.assertEqual(self.reviews[-1], self.c)
        self.assertNotIn(self.target, self.reviews)
        self.assertEqual(self.ctx.dag.proof(self.a), 'Stored proof.')
        self.assertEqual(self.ctx.dag.suspension().suspended, {self.a, self.b, self.target})

    def repair_with_script(self):
        self.concurrent_repair()
        scratch = self.root / 'scratch'
        runner = SimpleNamespace(scratch_dir=scratch)
        self.enterContext(patch('proofs.cli.main.code_setup.setup_code', return_value=Code(runner=runner)))

        def prover(ctx, *args, **kwargs):
            script = ctx.loop.code_dir / 'prover' / 's1.py'
            script.parent.mkdir(parents=True)
            script.write_text('print("RESULT: 3")')
            h = files.sha256(script)
            files.log_path(script).write_text(json.dumps({'script_sha256': h, 'status': 'ok', 'result': 3}))
            reply = json.loads(proof(self.b)[0])
            reply['code_runs'] = [h[:8]]
            return json.dumps(reply), '', None

        self.agents.side_effect = prover
        return runner

    def test_pending_scripts_survive_until_publication(self):
        runner = self.repair_with_script()
        self.assertEqual(self.audit('--parallel', '2', '--tools', 'python'), 0, self.logs())
        entry, = self.ctx.dag.lemmas[self.a]['code']
        self.assertEqual(computations.load_script(self.root, entry), 'print("RESULT: 3")')
        self.assertEqual(computations.load_runs(self.root)[0]['script_sha256'], entry['hash'])
        self.assertFalse(list(runner.scratch_dir.iterdir()))

    def test_missing_verdict_discards_pending_scripts_and_leaves_objections(self):
        runner = self.repair_with_script()
        self.answers[self.b] = [REJECT, OUTAGE]
        self.assertEqual(self.audit('--parallel', '2', '--tools', 'python'), 3, self.logs())
        self.assertIn('no verdict', self.logs())
        self.assertNotIn('changed from outside', self.logs())
        self.assertEqual(self.ctx.dag.proof(self.a), 'Stored proof.')
        self.assertTrue(self.ctx.dag.refutations_for(self.a))
        self.assertFalse(computations.load_runs(self.root))
        self.assertFalse(list(runner.scratch_dir.iterdir()))

    def test_outside_change_invalidates_pending_repair(self):
        self.concurrent_repair()
        next_pass = _Audit.next_pass

        def move(audit):
            node = {'statement': f'Claim {self.a}', 'proof': 'External proof.'}
            commit_reproof(self.ctx, self.a, node, _verified_hash(self.ctx.dag, node))
            return next_pass(audit)

        with patch.object(_Audit, 'next_pass', move):
            self.assertEqual(self.audit('--parallel', '2'), 3, self.logs())
        self.assertIn('changed from outside', self.logs())
        self.assertEqual(self.ctx.dag.proof(self.a), 'External proof.')

    def test_missing_verdict_is_not_a_rejection(self):
        self.add(self.target)
        self.answers[self.target] = [OUTAGE]
        self.assertEqual(self.audit(), 3)
        self.assertFalse(self.ctx.dag.refutations)
        self.assertEqual(self.reviews, [self.target])
        self.agents.assert_not_called()

    def test_missing_reconsideration_leaves_the_first_refutation(self):
        self.add(self.target)
        self.answers[self.target] = [REJECT, OUTAGE]
        self.assertEqual(self.audit(), 3)
        self.assertEqual(len(self.ctx.dag.refutations), 1)
        self.agents.assert_not_called()

    def test_new_citations_checked_before_parents_without_repeating_checks(self):
        self.add(self.a)
        self.add(self.b, self.a)
        self.add(self.c)
        self.add(self.d, self.c)
        self.add(self.target, self.b)
        self.answers[self.b] = [REJECT, REJECT]
        self.agents.side_effect = [proof(self.a, self.d)]
        self.assertEqual(self.audit('--parallel', '3', '--window-size', '0'), 0, self.logs())
        self.assertEqual(self.reviews, [self.a, self.b, self.b, self.b, self.c, self.d, self.target])
        self.assertEqual(self.ctx.dag.proof(self.b), 'Corrected proof.')
        self.assertFalse(self.ctx.dag.refutations)
        self.ctx.ui.start.assert_called_once()
        self.ctx.ui.close.assert_called_once()
        self.assertEqual(self.audit_ctx.settings.window_size, 0)

    def test_failed_repair_blocks_only_its_branch(self):
        self.add(self.a)
        self.add(self.b, self.a)
        self.add(self.c)
        self.add(self.target, self.b, self.c)
        self.answers[self.a] = [REJECT, REJECT]
        self.agents.side_effect = [OTHER]
        self.assertEqual(self.audit('--max-proof-attempts', '1'), 1, self.logs())
        self.assertEqual(self.reviews, [self.a, self.a, self.c])
        self.assertEqual(self.ctx.dag.suspension().suspended, {self.a, self.b, self.target})
        self.assertIn('1 failed; 2 blocked', self.logs())

    def test_new_dependency_can_fail_even_after_target_reproved(self):
        self.add(self.a)
        self.add(self.target)
        self.answers = {self.target: [REJECT, REJECT], self.a: [REJECT, REJECT]}
        self.agents.side_effect = [proof(self.a), OTHER]
        self.assertEqual(self.audit('--max-proof-attempts', '1'), 1, self.logs())
        self.assertEqual(self.reviews, [self.target] * 3 + [self.a] * 2)
        self.assertTrue(self.ctx.dag.suspension().has(self.target))

    def test_replacement_waits_for_new_dependency_then_reworks_only_in_scope(self):
        self.add(self.a)
        self.add(self.b, self.a)
        self.add(self.c, self.a)  # outside the target closure
        self.add(self.d)
        self.add(self.target, self.b)
        self.answers[self.a] = [REJECT, REJECT]

        def replies():
            yield OTHER
            yield REVISE
            yield proof(self.d)
            yield KEEP
            new, = self.audit_ctx.dag.lemmas.keys() - self.ctx.dag.lemmas.keys()
            yield proof(new)

        self.agents.side_effect = replies()
        self.assertEqual(self.audit('--parallel', '2'), 0, self.logs())
        self.assertEqual(self.reviews, [self.a] * 3 + [self.d, self.b, self.target])
        self.assertEqual(self.ctx.dag.suspension().suspended, {self.a, self.c})
        self.assertIn('1 re-worked; 1 restated', self.logs())
        self.assertIn('A weaker claim', self.agents.call_args_list[3].args[2])

    def test_restatement_of_target_is_not_success(self):
        self.add(self.target)
        self.answers[self.target] = [REJECT, REJECT]
        self.agents.side_effect = [OTHER, REVISE, proof()]
        self.assertEqual(self.audit(), 1, self.logs())
        self.assertIn('original target was not verified', self.logs())
        self.assertTrue(self.ctx.dag.suspension().has(self.target))

    def test_restated_dependency_of_a_replacement_is_reworked_first(self):
        self.add(self.a)
        self.add(self.b)
        self.add(self.target, self.a)
        self.answers = {self.a: [REJECT, REJECT], self.b: [REJECT, REJECT]}

        def replies():
            yield OTHER
            yield REVISE
            yield proof(self.b)
            a_new, = self.audit_ctx.dag.lemmas.keys() - self.ctx.dag.lemmas.keys()
            yield OTHER
            yield REVISE
            yield proof()
            yield KEEP
            b_new, = self.audit_ctx.dag.lemmas.keys() - self.ctx.dag.lemmas.keys() - {a_new}
            yield proof(b_new)
            yield KEEP
            yield proof(a_new)

        self.agents.side_effect = replies()
        self.assertEqual(self.audit(), 0, self.logs())
        dag = self.ctx.dag
        a_new, = dag.lemmas[self.target]['cited_lemmas']
        b_new, = dag.lemmas[a_new]['cited_lemmas']
        self.assertNotIn(b_new, [self.a, self.b])
        self.assertEqual(self.reviews, [self.a] * 3 + [self.b] * 3 + [a_new, self.target])
        self.assertEqual(dag.suspension().suspended, {self.a, self.b})

    def test_final_check_catches_late_refutation_even_with_valid_certificates(self):
        self.add(self.a)
        self.add(self.target, self.a)

        def late_refutation(ctx, *args, **kwargs):
            moved = run_workers(ctx, *args, **kwargs)
            dag = ctx.dag
            refutations.record(self.root, self.a, dag.hash(self.a), 'carol', 'mock',
                               'reject', 'gap', dag.lemmas[self.a]['file'])
            ctx.refresh()
            return moved

        with patch('proofs.loops.audit.run_workers', side_effect=late_refutation):
            self.assertEqual(self.audit(), 3, self.logs())
        self.assertEqual(self.reviews, [self.a, self.target])
        self.assertTrue(self.ctx.dag.suspension().has(self.target))
        self.assertNotIn('Full verification complete', self.logs())

    def test_script_mismatch_needs_a_second_execution_not_just_a_review(self):
        self.add(self.target)
        results = iter([('mismatch', 'different output', 'python'), ('match', '', '')])

        def execute(ctx, lid, node, verbose):
            self.assertTrue(ctx.code.run_code)
            return next(results)

        with patch('proofs.cli.main.code_setup.setup_code', return_value=Code()), \
                patch('proofs.loops.verify._reexecute', side_effect=execute) as rerun:
            self.assertEqual(self.audit('--run-code', '--tools', 'python'), 0, self.logs())
        self.assertEqual(rerun.call_count, 2)
        self.assertFalse(self.ctx.dag.refutations)
        self.assertEqual(self.reviews, [self.target])
        self.agents.assert_not_called()

    def test_execution_refutation_requires_reexecution(self):
        self.add(self.target)
        dag = self.ctx.dag
        refutations.record(self.root, self.target, dag.hash(self.target), 'bob', 'exec:python',
                           'reject', 'different result', dag.lemmas[self.target]['file'])
        self.assertEqual(self.audit(), 3)
        self.assertFalse(self.reviews)
        self.agents.assert_not_called()
        self.assertTrue(self.ctx.dag.suspension().has(self.target))
