import unittest

from decision.layer import DecisionLayer
from query.understanding import QueryUnderstandingLayer


class VoltaRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.query_layer = QueryUnderstandingLayer()
        self.decision = DecisionLayer()

    def test_economic_queries_do_not_route_as_stock_quotes(self) -> None:
        cases = [
            ("What is the GDP of Liechtenstein?", "what is the gdp of liechtenstein"),
            ("What is the GDP per capita of Singapore?", "what is the gdp per capita of singapore"),
            ("What is the current inflation rate in the UK?", "what is the inflation rate of united kingdom"),
            ("What is the unemployment rate in Germany?", "what is the unemployment rate of germany"),
        ]

        for raw, expected_canonical in cases:
            with self.subTest(raw=raw):
                qr = self.query_layer.process(raw)
                self.assertEqual(qr.relation_type, "economic_indicator")
                self.assertEqual(qr.target_variable, "economic_indicator")
                self.assertEqual(qr.canonical_query, expected_canonical)
                self.assertNotIn("ticker", qr.linked_entities)

    def test_population_snippet_is_not_accepted_as_gdp(self) -> None:
        qr = self.query_layer.process("What is the GDP of Liechtenstein?")
        bad_evidence = "Liechtenstein has a population of about 39,000 people and covers 160 square km."

        self.assertFalse(self.decision._economic_indicator_evidence_valid(qr, bad_evidence))
        self.assertEqual(self.decision._extract_economic_value(bad_evidence, qr.raw_query), "")

    def test_price_quote_janitor_compacts_long_snippet(self) -> None:
        qr = self.query_layer.process("What is Apple stock price today?")
        raw_text = (
            "# Apple quote\n"
            "| field | value |\n"
            "| price | $189.23 |\n"
            "| change | +1.12% |\n"
            "| updated | 3:59 PM EDT |\n"
            + ("extra noise " * 80)
        )

        compact = self.decision._compact_price_quote_evidence(qr, raw_text, raw_text)

        self.assertIn("$189.23", compact)
        self.assertIn("Apple", compact)
        self.assertLess(len(compact), 140)
        self.assertTrue(self.decision._price_quote_evidence_valid(qr, compact))


if __name__ == "__main__":
    unittest.main()
