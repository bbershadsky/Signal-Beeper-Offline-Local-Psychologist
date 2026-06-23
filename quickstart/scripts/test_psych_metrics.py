#!/usr/bin/env python3
"""Regression tests for psych_metrics scoring and export safety."""

from __future__ import annotations

import unittest

from build_analysis_html import assemble_payload
from psych_metrics import analyze, score_message


class PsychMetricsTests(unittest.TestCase):
    def test_negated_emotion_does_not_count_as_anger_or_negative(self) -> None:
        score = score_message("I'm not angry, just tired.")

        self.assertEqual(score["emotions"]["anger"], 0)
        self.assertEqual(score["negative"], 1)

    def test_attributed_quote_does_not_count_as_sender_distortion(self) -> None:
        score = score_message("She said 'you always do this' and then left.")

        self.assertEqual(score["absolutist"], 0)
        self.assertEqual(score["distortions"], 0)
        self.assertEqual(score["quoted_spans_removed"], 1)

    def test_boundary_matching_avoids_substring_false_positives(self) -> None:
        score = score_message("I had a business meeting today.")

        self.assertEqual(score["self_plural"], 0)

    def test_multi_word_lexicon_phrases_match_with_boundaries(self) -> None:
        score = score_message("I want to level up my skills this quarter.")

        self.assertGreaterEqual(score["values"]["mastery"], 1)

        dorsal = score_message("I've been checked out all week.")
        self.assertGreaterEqual(dorsal["dorsal_vagal"], 1)

    def test_negated_phrase_does_not_count(self) -> None:
        score = score_message("I am not checked out, just tired.")

        self.assertEqual(score["dorsal_vagal"], 0)

    def test_mixed_distress_with_gratitude_still_counts_as_distress(self) -> None:
        score = score_message("I'm overwhelmed, thanks for listening.")

        self.assertGreaterEqual(score["negative"], 1)
        self.assertTrue(score["distress_signal"] >= 1)

        convos = [
            {
                "contact": "alice@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I'm overwhelmed, thanks for listening.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "That sounds really hard. I hear you.",
                    },
                ],
            }
        ]
        result = analyze(convos)
        self.assertEqual(result["overall_attunement"]["distress_episodes"], 1)
        self.assertEqual(result["overall_attunement"]["attuned_responses"], 1)

    def test_distress_burst_groups_into_single_episode(self) -> None:
        convos = [
            {
                "contact": "bob@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I am upset and overwhelmed.",
                    },
                    {
                        "role": "user",
                        "timestamp": 1700000010000,
                        "content": "Also really stressed and anxious.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000020000,
                        "content": "That sounds really hard. I hear you.",
                    },
                ],
            }
        ]
        result = analyze(convos)
        att = result["overall_attunement"]

        self.assertEqual(att["distress_episodes"], 1)
        self.assertEqual(att["distress_turn_messages"], 2)
        self.assertEqual(att["attuned_responses"], 1)

    def test_attunement_counts_permissioning_and_gratitude(self) -> None:
        convos = [
            {
                "contact": "carol@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I feel awful and alone right now.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "Do you want advice or just someone to listen?",
                    },
                ],
            }
        ]
        result = analyze(convos)

        self.assertEqual(result["overall_attunement"]["attuned_responses"], 1)
        self.assertGreaterEqual(
            result["overall_attunement"]["attunement_components"].get("permission", 0),
            1,
        )

    def test_logistical_question_does_not_count_as_attunement(self) -> None:
        neutral_question = score_message("What time is it?")
        supportive_question = score_message("What do you need right now?")

        self.assertEqual(neutral_question["supportive_questions"], 0)
        self.assertGreaterEqual(supportive_question["supportive_questions"], 1)

        convos = [
            {
                "contact": "carol@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I am upset and overwhelmed.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "What time is it?",
                    },
                ],
            }
        ]
        result = analyze(convos)

        self.assertEqual(result["overall_attunement"]["distress_episodes"], 1)
        self.assertEqual(result["overall_attunement"]["attuned_responses"], 0)

    def test_single_generic_negative_word_does_not_create_distress_episode(self) -> None:
        convos = [
            {
                "contact": "erin@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "This is annoying.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "That sounds frustrating.",
                    },
                ],
            }
        ]
        result = analyze(convos)

        self.assertEqual(result["overall_attunement"]["distress_episodes"], 0)

    def test_personal_negative_emotion_can_create_distress_episode(self) -> None:
        convos = [
            {
                "contact": "frank@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I am angry.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "What do you need right now?",
                    },
                ],
            }
        ]
        result = analyze(convos)

        self.assertEqual(result["overall_attunement"]["distress_episodes"], 1)
        self.assertEqual(result["overall_attunement"]["attuned_responses"], 1)

    def test_anti_attunement_detection(self) -> None:
        convos = [
            {
                "contact": "dave@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I am upset and overwhelmed.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "You should just calm down and fix it tomorrow.",
                    },
                ],
            }
        ]
        result = analyze(convos)
        overall = result["overall_attunement"]
        self.assertEqual(overall["anti_patterns"], 1)
        self.assertEqual(overall["anti_attunement_components"].get("defensiveness", 0), 1)
        self.assertEqual(overall["anti_attunement_components"].get("solutioning", 0), 1)

        contact_data = result["per_contact"][0]
        self.assertEqual(contact_data["anti_patterns"], 1)
        self.assertEqual(contact_data["anti_attunement_components"].get("defensiveness", 0), 1)
        self.assertEqual(contact_data["anti_attunement_components"].get("solutioning", 0), 1)

    def test_negated_anti_attunement_patterns_do_not_count(self) -> None:
        score = score_message("I won't tell you to calm down. I don't think you should fix it.")

        self.assertEqual(score["defensiveness"], 0)
        self.assertEqual(score["solutioning"], 0)

        convos = [
            {
                "contact": "dave@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I am upset and overwhelmed.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "I won't tell you to calm down. I don't think you should fix it.",
                    },
                ],
            }
        ]
        result = analyze(convos)

        self.assertEqual(result["overall_attunement"]["anti_patterns"], 0)

    def test_repair_latency_tracking(self) -> None:
        convos = [
            {
                "contact": "dave@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I am terribly upset and sad.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000060000,
                        "content": "You should just fix it.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000120000,
                        "content": "Just calm down.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000180000,
                        "content": "I hear you, that makes sense.",
                    },
                ],
            }
        ]
        result = analyze(convos)
        contact_data = result["per_contact"][0]
        self.assertEqual(contact_data["anti_patterns"], 1)
        self.assertEqual(contact_data["avg_repair_messages"], 2.0)

    def test_recommendations_include_evidence_and_confidence(self) -> None:
        convos = [
            {
                "contact": "alice@example.com",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": 1700000000000,
                        "content": "I am upset and overwhelmed.",
                    },
                    {
                        "role": "assistant",
                        "timestamp": 1700000010000,
                        "content": "You should just fix it tomorrow.",
                    },
                ],
            }
        ]

        result = analyze(convos)

        self.assertIn("metadata", result)
        self.assertIn("data_quality", result)
        self.assertTrue(result["recommendations"])
        self.assertIn("evidence", result["recommendations"][0])
        self.assertIn("confidence", result["recommendations"][0])

    def test_safe_export_hashes_contacts_and_strips_examples(self) -> None:
        convos = [
            {
                "contact": "alice@example.com",
                "messages": [
                    {
                        "role": "assistant",
                        "timestamp": 1700000010000,
                        "content": "I always mess this up and I should be better.",
                    },
                ],
            }
        ]

        result = analyze(convos, safe_export=True)

        self.assertTrue(result["metadata"]["privacy"]["contacts_hashed"])
        self.assertEqual(result["per_contact"][0]["contact"].startswith("[CONTACT_"), True)
        for rec in result["recommendations"]:
            self.assertNotIn("examples", rec)
            self.assertNotIn("examples_label", rec)

    def test_html_safe_export_removes_preview_and_top_words(self) -> None:
        convos = [
            {
                "contact": "alice@example.com",
                "messages": [
                    {
                        "role": "assistant",
                        "timestamp": 1700000010000,
                        "content": "private raw phrase",
                    },
                ],
            }
        ]

        payload = assemble_payload(
            convos,
            {},
            {"conversations": "memory", "redaction_report": "memory"},
            safe_export=True,
        )

        self.assertEqual(payload["per_contact"][0]["preview"], [])
        self.assertEqual(payload["top_words"], [])
        self.assertTrue(payload["per_contact"][0]["contact"].startswith("[CONTACT_"))


if __name__ == "__main__":
    unittest.main()
