import json
import math
import tempfile
import unittest
from pathlib import Path

from src.analysis.topic_quality import (
    build_document_frequency,
    compute_pairwise_jaccard,
    compute_topic_diversity,
    compute_umass_coherence,
    evaluate_topic_artifact,
    parse_topic_artifact_name,
)


class TopicQualityTests(unittest.TestCase):
    def test_umass_coherence_uses_training_document_cooccurrence(self):
        token_lists = [
            ["hair", "shampoo", "scent"],
            ["hair", "shampoo"],
            ["scent", "soap"],
        ]
        doc_freq, pair_doc_freq = build_document_frequency(token_lists)

        coherence = compute_umass_coherence(["hair", "shampoo", "scent"], doc_freq, pair_doc_freq)

        expected = math.log((2 + 1) / 2) + math.log((1 + 1) / 2) + math.log((1 + 1) / 2)
        self.assertAlmostEqual(coherence, expected)

    def test_topic_diversity_drops_when_topics_repeat_words(self):
        topic_word_lists = [["hair", "shampoo"], ["hair", "scent"]]

        diversity = compute_topic_diversity(topic_word_lists, top_n=2)

        self.assertEqual(diversity, 0.75)

    def test_pairwise_jaccard_is_one_for_duplicate_topics(self):
        similarity = compute_pairwise_jaccard([["hair", "shampoo"], ["hair", "shampoo"]])

        self.assertEqual(similarity, 1.0)

    def test_parse_topic_artifact_name_reads_model_k_and_seed(self):
        self.assertEqual(parse_topic_artifact_name(Path("lda_k20_seed42_topic_words.json")), ("LDA", 20, 42))
        self.assertEqual(parse_topic_artifact_name(Path("btm_k5_seed2024_topic_words.json")), ("BTM", 5, 2024))

    def test_evaluate_topic_artifact_reports_duplicate_topics(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            topic_path = Path(tmp_dir) / "lda_k2_seed42_topic_words.json"
            topic_path.write_text(
                json.dumps({"0": ["hair", "shampoo"], "1": ["hair", "shampoo"]}),
                encoding="utf-8",
            )

            row = evaluate_topic_artifact(
                topic_words_path=topic_path,
                token_lists=[["hair", "shampoo"], ["hair"]],
                top_n=2,
            )

        self.assertEqual(row["topic_model"], "LDA")
        self.assertEqual(row["K"], 2)
        self.assertEqual(row["seed"], 42)
        self.assertEqual(row["empty_or_duplicate_topic_count"], 1)
        self.assertEqual(row["topic_diversity"], 0.5)


if __name__ == "__main__":
    unittest.main()
