"""Agent proof tools on real, changing DAG snapshots (no model server)."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from proofs import tools
from proofs.cli.flags import add_settings_flags
from proofs.core.dag import RecordMissing, _verified_hash, commit_lemma_to_dag, commit_reproof
from proofs.loops import prompts, reasoning, strategies
from proofs.tools.search_lemmas.index import LemmaIndex
from proofs.workspace import settings
from tests.test_planning_run import PlanningCase


class ProofToolsTests(PlanningCase):
    def commit(self, proof, *, certified=True):
        lid = f'alice/123/{len(self.ctx.dag.lemmas):06x}'
        node = {'statement': 'Statementonly ' + lid, 'proof': proof}
        h = _verified_hash(self.ctx.dag, node) if certified else None
        return commit_lemma_to_dag(self.ctx, lid, node, h)

    def offer(self, role='planner', *, exclude=(), hidden=0):
        dag = self.ctx.dag
        return tools.offered(self.ctx, tools.Call(
            role, dag=dag, lemmas=dag.lemmas, suspended=set(exclude), hidden=hidden,
            window=set() if hidden else set(dag.lemmas)))

    def search(self, offered, query, offset=0, budget=None):
        return json.loads(offered.run('search_proofs', {'query': query, 'offset': offset}, budget))

    def test_roles_full_statement_window_and_lazy_lookup(self):
        self.assertIsNone(self.offer())
        text = 'A contradiction follows by descent.'
        lid = self.commit(text)
        self.ctx.loop.window = strategies.Window(((lid,),))
        for role in ('planner', 'lemma_generator', 'prover', 'reviser'):
            offered = prompts.agent_tools(self.ctx, role, self.ctx.dag)
            self.assertEqual(set(offered.names()), {'lookup_proof', 'search_proofs'})
            self.assertEqual(json.loads(offered.run('lookup_proof', {'lemma_id': lid})),
                             {'id': lid, 'proof': text})
        for role in ('verifier', 'verifier_1', 'coding_verifier', 'librarian'):
            self.assertIsNone(self.offer(role))
        self.assertIsNone(self.offer(exclude=[lid]))
        self.assertIsNone(self.ctx.run.search_index)
        self.assertIsNone(self.ctx.run.proof_index)

    def test_search_is_global_but_only_matches_proof_text(self):
        a = self.commit('By the pigeonhole principle.')
        b = self.commit('This condition is vacuous.')
        offered = self.offer()
        self.assertEqual(self.search(offered, 'vacu*'),
                         {'proofs': [{'id': b, 'proof': self.ctx.dag.proof(b)}]})
        self.assertEqual(self.search(offered, '"pigeonhole principle"')['proofs'],
                         [{'id': a, 'proof': self.ctx.dag.proof(a)}])
        self.assertFalse(self.search(offered, 'statementonly')['proofs'])
        self.assertIsNone(self.ctx.run.search_index)
        both = self.offer(hidden=2)
        self.assertFalse(json.loads(both.run('search_lemmas', {'query': 'vacu*'}))['lemmas'])
        self.assertEqual(len(json.loads(both.run('search_lemmas', {'query': 'statementonly'}))['lemmas']), 2)
        self.assertIn('lookup_lemmas', both.names())

    def test_suspension_and_repair_exclusions_apply_to_both_tools(self):
        suspended = self.commit('Common text.', certified=False)
        self.assertIsNone(self.offer())
        forbidden = self.commit('Common text too.')
        allowed = self.commit('Common argument.')
        self.assertEqual(len(self.search(self.offer(), 'common')['proofs']), 2)
        offered = self.offer('reviser', exclude=[forbidden])
        for lid in (suspended, forbidden, 'unknown'):
            self.assertTrue(offered.run('lookup_proof', {'lemma_id': lid}).startswith('error:'))
        self.assertEqual(self.search(offered, 'common')['proofs'],
                         [{'id': allowed, 'proof': 'Common argument.'}])
        self.assertEqual(len(self.search(self.offer(), 'common')['proofs']), 2)

    def test_validation_before_index_build(self):
        self.commit('An argument.')
        offered = self.offer()
        for invalid in (None, 3, '', '  ', [], {}):
            self.assertTrue(offered.run('lookup_proof', {'lemma_id': invalid}).startswith('error:'))
            self.assertTrue(offered.run('search_proofs', {'query': invalid}).startswith('error:'))
        for invalid in (None, -1, '1', True, 1.5):
            self.assertTrue(offered.run('search_proofs', {'query': 'a', 'offset': invalid}).startswith('error:'))
        self.assertIsNone(self.ctx.run.proof_index)

    def test_settings_and_pagination(self):
        ids = {self.commit(f'Induction step {n}.') for n in range(5)}
        offered = self.offer()
        first = self.search(offered, 'induction')
        self.assertEqual(len(first['proofs']), 3)
        self.assertTrue(first['more'])
        self.assertEqual(first['next_offset'], 3)
        last = self.search(offered, 'induction', first['next_offset'])
        self.assertNotIn('more', last)
        self.assertEqual({e['id'] for e in first['proofs'] + last['proofs']}, ids)
        self.assertFalse(self.search(offered, 'induction', 5)['proofs'])
        key = 'tools.max_search_proofs'
        self.assertEqual(settings.template()[key], 3)
        path = self.root / 'settings.json'
        path.write_text(json.dumps({key: 1}))
        self.ctx.settings = settings.resolve(path)
        self.assertEqual(len(self.search(self.offer(), 'induction')['proofs']), 1)
        parser = argparse.ArgumentParser()
        add_settings_flags(parser)
        args = parser.parse_args(['--max-search-proofs', '-1'])
        self.ctx.settings = settings.resolve(path, settings.flag_values(args))
        self.assertEqual(len(self.search(self.offer(), 'induction')['proofs']), 5)
        self.assertEqual(self.ctx.settings.max_search, 5)
        with self.assertRaises(settings.SettingsError):
            settings.resolve(flags={key: 0})

    def test_switching_proof_snapshots_does_not_prune_rare_words(self):
        self.ctx.settings.max_search_proofs = -1
        words = ['amber', 'birch', 'cedar', 'dove', 'elm']
        query = ' '.join(words)
        for _ in range(16):
            self.commit('filler')
        for word in words[:3]:
            self.commit(word)
        old = self.offer()
        for word in words[3:]:
            self.commit(word)
        new = self.offer()
        initial = self.search(new, query)['proofs']
        self.assertEqual({p['proof'] for p in initial}, set(words))
        for _ in range(6):
            self.assertEqual(len(self.search(old, query)['proofs']), 3)
            self.assertEqual(self.search(new, query)['proofs'], initial)

    def test_replacements_and_deletions_use_live_document_counts(self):
        words = ['amber', 'birch', 'cedar'] + ['dove'] * 4 + ['filler'] * 13
        index = LemmaIndex.build((str(i), word) for i, word in enumerate(words))

        def hits():
            return set(index.search('amber birch cedar dove', None, lambda lid: True))

        # Four out of twenty is retained, but four out of nineteen is common.
        self.assertEqual(len(hits()), 7)
        index.remove('19')
        index.remove('19')
        self.assertEqual(hits(), {'0', '1', '2'})
        index.put('19', 'filler')
        for _ in range(6):
            index.put('3', 'other')
            self.assertEqual(len(hits()), 6)
            index.put('3', 'dove')
            self.assertEqual(len(hits()), 7)

    def test_reproof_and_addition_between_parallel_searches(self):
        lid = self.commit('By induction.')
        old = self.offer()
        self.assertTrue(self.search(old, 'induction')['proofs'])
        index = self.ctx.run.proof_index
        node = {'statement': self.ctx.dag.lemmas[lid]['statement'], 'proof': 'By symmetry.'}
        commit_reproof(self.ctx, lid, node, _verified_hash(self.ctx.dag, node))
        self.commit('By contradiction.')
        new = self.offer()

        def check(is_new):
            offered = new if is_new else old
            proof = 'By symmetry.' if is_new else 'By induction.'
            query, wrong = ('symmetry', 'induction') if is_new else ('induction', 'symmetry')
            self.assertEqual(self.search(offered, query)['proofs'], [{'id': lid, 'proof': proof}])
            self.assertEqual(json.loads(offered.run('lookup_proof', {'lemma_id': lid}))['proof'], proof)
            self.assertFalse(self.search(offered, wrong)['proofs'])
            self.assertEqual(bool(self.search(offered, 'contradiction')['proofs']), is_new)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check, [True, False] * 4))
        self.assertIs(self.ctx.run.proof_index, index)

    def test_disappeared_version_does_not_hide_other_matches_or_use_new_text(self):
        a = self.commit('Shared original.')
        b = self.commit('Shared remaining argument.')
        c = self.commit('Shared and much longer remaining argument.')
        old = self.offer()
        self.assertEqual(len(self.search(old, 'shared')['proofs']), 3)
        dag = self.ctx.dag
        path = self.root / dag.lemmas[a]['file']
        path.write_bytes(path.read_bytes().replace(b'Shared original.', b'Shared replacement.'))
        with self.assertRaises(RecordMissing):
            dag.proof(a)
        self.assertTrue(old.run('lookup_proof', {'lemma_id': a}).startswith('error:'))
        self.ctx.settings.max_search_proofs = 1
        one = self.offer()
        first = self.search(one, 'shared')
        self.assertEqual(first['proofs'], [{'id': b, 'proof': dag.proof(b)}])
        self.assertEqual(self.search(one, 'shared', first['next_offset']),
                         {'proofs': [{'id': c, 'proof': dag.proof(c)}]})
        self.ctx.refresh()
        self.assertFalse(self.search(self.offer(), 'original')['proofs'])
        self.assertFalse(self.search(old, 'replacement')['proofs'])
        self.assertFalse(self.search(old, 'original')['proofs'])

    def test_failed_update_discards_index_but_lookup_still_works(self):
        self.commit('Induction.')
        self.search(self.offer(), 'induction')
        lid = self.commit('Descent.')
        offered = self.offer()
        with patch.object(self.ctx.run.proof_index.index, 'put', side_effect=RuntimeError('failed update')):
            self.assertTrue(offered.run('search_proofs', {'query': 'descent'}).startswith('error:'))
        self.assertIsNone(self.ctx.run.proof_index)
        expected = {'id': lid, 'proof': 'Descent.'}
        self.assertEqual(json.loads(offered.run('lookup_proof', {'lemma_id': lid})), expected)
        self.assertIsNone(self.ctx.run.proof_index)
        self.assertEqual(self.search(offered, 'descent')['proofs'], [expected])

    def test_longest_prefix_json_refit_and_restore(self):
        proof = ('ℓ → "a"\n\\mathbb{Z}\t' * 2000).strip()
        lid = self.commit(proof)
        offered = self.offer()
        args = {'lemma_id': lid}
        full = offered.run('lookup_proof', args)
        self.assertEqual(json.loads(full), {'id': lid, 'proof': proof})
        with patch.object(self.ctx.dag, 'proof', side_effect=AssertionError('reran lookup')):
            for size in (150, 223, 500, 1001, len(full) - 1):
                page = tools.cut_to_budget(full, size)
                item = json.loads(page)
                self.assertEqual(item, {'id': lid, 'proof': proof[:len(item['proof'])],
                                        'truncated': True, 'total_characters': len(proof)})
                self.assertLessEqual(len(page), size)
                item['proof'] += proof[len(item['proof'])]
                self.assertGreater(len(json.dumps(item, ensure_ascii=False)), size)
                self.assertEqual(tools.restore_result(page, len(full)), full)
            empty = tools.cut_to_budget(page, 1)
            self.assertEqual(empty, tools.NO_ROOM)
            self.assertEqual(tools.restore_result(empty, len(full)), full)
            result = reasoning._ToolResult('lookup_proof', json.dumps(args), full)
            fitted, cost = reasoning._fit_results([result], len(full), 500, lambda rs: len(rs[0].text))
            self.assertLessEqual(cost, 500)
            self.assertTrue(json.loads(fitted[0].text)['truncated'])
            self.assertEqual(tools.restore_result(fitted[0].text, len(full)), full)

    def test_search_prefers_whole_proofs_then_pages_at_the_cut(self):
        for i in range(5):
            self.commit(f'Telescoping {i}: ' + 'x' * 500)
        offered = self.offer()
        args = {'query': 'telescoping', 'offset': 1}
        full = offered.run('search_proofs', args)
        all_entries = json.loads(full)['proofs']
        page = offered.run('search_proofs', args, budget=1300)
        self.assertEqual(json.loads(page), {'proofs': all_entries[:2], 'more': True, 'next_offset': 3})
        self.assertEqual(self.search(offered, 'telescoping', 3)['proofs'][0], all_entries[2])
        prefix = tools.cut_to_budget(page, 300)
        self.assertEqual(len(prefix), 300)
        cut = json.loads(prefix)
        self.assertEqual(cut['next_offset'], 2)
        self.assertTrue(cut['more'])
        self.assertEqual(len(cut['proofs']), 1)
        item = cut['proofs'][0]
        self.assertTrue(item['truncated'])
        self.assertEqual(item['total_characters'], len(all_entries[0]['proof']))
        self.assertTrue(all_entries[0]['proof'].startswith(item['proof']))
        self.assertEqual(tools.restore_result(prefix, 1300), page)
        self.assertEqual(tools.restore_result(prefix, len(full)), full)
