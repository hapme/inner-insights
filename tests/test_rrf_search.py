import unittest

from rrf_search import reciprocal_rank_fusion


def vector(row_id, score=0.9):
    return {'id': row_id, 'similarity': score, 'metadata': {'book_title': 'Test'}}


def bm25(row_id, score=100.0):
    return {'id': row_id, 'bm25_score': score, 'metadata': {'book_title': 'Test'}}


class RRFTests(unittest.TestCase):
    def test_agreement_combines_one_based_ranks_and_missing_lists_contribute_zero(self):
        result = reciprocal_rank_fusion([vector(1), vector(2)], [bm25(2), bm25(3)])
        self.assertEqual([r['id'] for r in result], [2, 1, 3])
        both = result[0]
        self.assertAlmostEqual(both['rrf_score'], 1 / 62 + 1 / 61)
        self.assertEqual((both['vector_rank'], both['bm25_rank']), (2, 1))
        self.assertEqual(both['matched_by'], ['vector', 'bm25'])
        self.assertAlmostEqual(result[1]['rrf_score'], 1 / 61)
        self.assertIsNone(result[1]['bm25_rank'])

    def test_raw_score_scale_does_not_affect_fusion(self):
        a = reciprocal_rank_fusion([vector(1, 0.1), vector(2, 0.01)], [bm25(2, 1e12)])
        b = reciprocal_rank_fusion([vector(1, 0.99), vector(2, 0.98)], [bm25(2, 0.00001)])
        self.assertEqual([(r['id'], r['rrf_score']) for r in a], [(r['id'], r['rrf_score']) for r in b])

    def test_duplicates_do_not_double_count_or_shift_unique_ranks(self):
        inputs = [vector(1), vector(1), vector(2)]
        result = reciprocal_rank_fusion(inputs, [])
        self.assertEqual([r['id'] for r in result], [1, 2])
        self.assertAlmostEqual(result[0]['rrf_score'], 1 / 61)
        self.assertAlmostEqual(result[1]['rrf_score'], 1 / 62)
        self.assertNotIn('rrf_score', inputs[0])

    def test_empty_side_top_k_and_stable_ties(self):
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        self.assertEqual(reciprocal_rank_fusion([], [bm25(7)])[0]['bm25_rank'], 1)
        result = reciprocal_rank_fusion([vector(2)], [bm25(1)], top_k=1)
        self.assertEqual(result[0]['id'], 1)
        self.assertAlmostEqual(result[0]['rrf_score'], 1 / 61)

    def test_invalid_rank_constant_or_result_limit(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([], [], rank_constant=-1)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([], [], top_k=0)


if __name__ == '__main__':
    unittest.main()
