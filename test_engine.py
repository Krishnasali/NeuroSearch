import unittest
from engine import analyze
from benchmark import evaluate


class SearchTests(unittest.TestCase):
    def test_known(self):
        self.assertEqual(analyze([], 'weekly sales', 'Lexical')['rows'][0][0], 'Retail forecasting')

    def test_no_match(self):
        self.assertFalse(analyze([], 'qqqqq', 'Rank fusion')['rows'])

    def test_relevance(self):
        recall,mrr=evaluate('Rank fusion')
        self.assertGreaterEqual(mrr,.75)
        self.assertGreaterEqual(recall,.5)
