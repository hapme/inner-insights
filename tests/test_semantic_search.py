import unittest

import numpy as np

from semantic_search import DIMENSIONS, MODEL, QUERY_INSTRUCTION, query_vector, stored_model_identity


class QueryTests(unittest.TestCase):
    def model(self, length=20):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return [1] * length

        class Model:
            max_seq_length = 512
            tokenizer = Tokenizer()
            received = None

            def encode(self, text, **kwargs):
                self.received = text
                return np.ones(DIMENSIONS, dtype=np.float16)
        return Model()

    def test_instruction_normalization_and_dimensions(self):
        model = self.model()
        vector = query_vector(model, '  What is meditation?  ')
        self.assertEqual(model.received, QUERY_INSTRUCTION + 'What is meditation?')
        self.assertEqual(vector.shape, (768,))
        self.assertEqual(vector.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1, places=5)

    def test_empty_and_overlong_queries_are_not_encoded(self):
        for query, length in [('   ', 20), ('Long query', 513)]:
            model = self.model(length)
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    query_vector(model, query)
                self.assertIsNone(model.received)


class IdentityTests(unittest.TestCase):
    def conn(self, identities):
        class Connection:
            def execute(self, query):
                return self

            def fetchone(self):
                return ('vector(768)',)

            def fetchall(self):
                return identities
        return Connection()

    def test_empty_and_mixed_spaces_are_rejected(self):
        for identities in [[], [(MODEL, 'one'), (MODEL, 'two')], [('other-model', 'one')]]:
            with self.subTest(identities=identities):
                with self.assertRaises(ValueError):
                    stored_model_identity(self.conn(identities))
        self.assertEqual(stored_model_identity(self.conn([(MODEL, 'one')])), (MODEL, 'one'))


if __name__ == '__main__':
    unittest.main()
