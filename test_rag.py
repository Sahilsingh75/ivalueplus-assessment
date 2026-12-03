import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psycopg

from evaluate import CASES, evaluate, main as run_evaluation
from ingest import read_articles
from rag import PROJECT_DIR, ServiceError, answer, openai_failure, redact_personal_data


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[0.1])]
        )
        self.article = {
            "doc_id": "KB-004",
            "title": "Email on mobile",
            "body": "Company mail works in Outlook mobile with Intune enrolment.",
        }
        self.draft = {
            "abstained": False,
            "answer": "Use Outlook mobile with Intune enrolment.",
            "evidence": [{"doc_id": "KB-004", "quote": self.article["body"]}],
        }
        with_settings = patch("rag.settings", return_value=("test-db", "test-model"))
        with_client = patch("rag.openai_client", return_value=self.client)
        with_retrieval = patch("rag.retrieve", return_value=[self.article])
        self.addCleanup(with_settings.stop)
        self.addCleanup(with_client.stop)
        self.addCleanup(with_retrieval.stop)
        with_settings.start()
        with_client.start()
        self.retrieve = with_retrieval.start()

    def model_replies(self, *replies):
        self.client.responses.create.side_effect = [
            SimpleNamespace(output_text=json.dumps(reply)) for reply in replies
        ]

    def test_contacts_are_removed_before_embedding_and_both_model_calls(self):
        self.model_replies(self.draft, {"publish_draft": True})
        email = "tester@example.com"
        phone = "+91 98765 43210"
        trace = {}
        result = answer(f"How do I get work mail on my phone? {email}, {phone}", trace=trace)
        embedding_input = self.client.embeddings.create.call_args.kwargs["input"][0]
        model_inputs = [call.kwargs["input"] for call in self.client.responses.create.call_args_list]
        for model_input in [embedding_input, *model_inputs]:
            self.assertNotIn(email, model_input)
            self.assertNotIn(phone, model_input)
        self.assertIn("[email removed]", embedding_input)
        self.assertIn("[phone removed]", embedding_input)
        self.assertEqual(result, {"answer": self.draft["answer"], "citations": ["KB-004"], "abstained": False})
        self.assertEqual(trace, {"retrieved_ids": ["KB-004"], "failure_reason": None})

    def test_no_support_abstains_even_with_retrieved_article(self):
        self.model_replies({"abstained": True, "answer": "", "evidence": []})
        trace = {}
        result = answer("How do I get a parking pass?", trace=trace)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["citations"], [])
        self.assertIn("raise a service desk ticket", result["answer"])
        self.assertEqual(trace["failure_reason"], "no_support")

    def test_rejects_missing_article_or_made_up_quote(self):
        for evidence in (
            [{"doc_id": "KB-099", "quote": self.article["body"]}],
            [{"doc_id": "KB-004", "quote": "Install and use Apple Mail."}],
        ):
            with self.subTest(evidence=evidence):
                self.client.responses.create.reset_mock()
                self.model_replies(dict(self.draft, evidence=evidence))
                trace = {}
                self.assertTrue(answer("Can I use Apple Mail?", trace=trace)["abstained"])
                self.assertEqual(trace["failure_reason"], "invalid_evidence")
                self.client.responses.create.assert_called_once()

    def test_verifier_can_reject_a_draft_with_a_real_quote(self):
        self.model_replies(dict(self.draft, answer="Use Apple Mail with Intune."), {"publish_draft": False})
        result = answer("Can I use Apple Mail?")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["citations"], [])

    def test_verifier_sees_other_rules_even_if_the_draft_left_them_out(self):
        self.model_replies(self.draft, {"publish_draft": False})
        extra = {"doc_id": "KB-003", "title": "Priority", "body": "P1 requires a call to ext. 4357."}
        self.retrieve.return_value = [self.article, extra]
        answer("What steps do I need to take?")
        verifier_input = json.loads(self.client.responses.create.call_args.kwargs["input"])
        self.assertIn(extra, verifier_input["articles"])

    def test_exact_quote_can_omit_markdown_emphasis(self):
        self.article["body"] = "Company mail works in **Outlook mobile** with Intune enrolment."
        self.model_replies(self.draft, {"publish_draft": True})
        self.assertEqual(answer("How do I get my company mail?")["citations"], ["KB-004"])

    def test_joined_evidence_is_verified_as_separate_excerpts(self):
        install = "Supported on Windows 11 and macOS 14+ only."
        policy = "Unsupported operating systems (including Linux) are not covered by this guide."
        self.article.update(doc_id="KB-007", body=f"{install}\n\n## Common errors\n\n{policy}")
        self.model_replies({
            "abstained": False,
            "answer": "ZenTunnel is not supported on Linux.",
            "evidence": [{"doc_id": "KB-007", "quote": f"{install} {policy}"}],
        }, {"publish_draft": True})
        self.assertEqual(answer("Does ZenTunnel work on Linux?")["citations"], ["KB-007"])
        payload = json.loads(self.client.responses.create.call_args.kwargs["input"])
        self.assertEqual([item["quote"] for item in payload["evidence"]], [install, policy])

    def test_adds_missing_sla_timing_from_verified_table_row(self):
        self.article.update(doc_id="KB-003", title="Priority", body="| P2 | Team impacted | 1 hour | 8 hours |")
        self.model_replies({
            "abstained": False,
            "answer": "The resolution target for a P2 ticket is 8 hours.",
            "evidence": [{"doc_id": "KB-003", "quote": self.article["body"]}],
        }, {"publish_draft": True})
        result = answer("What is the resolution target for a P2 ticket?")
        self.assertEqual(result["answer"], "The resolution target for a P2 ticket is 8 hours. First response: 1 hour.")
        payload = json.loads(self.client.responses.create.call_args.kwargs["input"])
        self.assertEqual(payload["draft"], result["answer"])

    def test_database_error_reports_setup_error_instead_of_claiming_no_answer(self):
        self.retrieve.side_effect = psycopg.OperationalError("database offline")
        with self.assertRaisesRegex(ServiceError, "knowledge base is unavailable"):
            answer("What is a P2 ticket?")
        self.client.responses.create.assert_not_called()

    def test_redaction_keeps_kb_ids_error_codes_and_extensions(self):
        question = "KB-007: ZT-401 at 192.168.123.123. Should I call ext. 4357 from (212) 555-0173?"
        self.assertEqual(redact_personal_data(question), question.replace("(212) 555-0173", "[phone removed]"))

    def test_redaction_accepts_pasted_phone_spacing(self):
        for phone in ("+91\u00a098765\u00a043210", "+91 98765\n43210"):
            with self.subTest(phone=phone):
                self.assertEqual(redact_personal_data(f"Call {phone}."), "Call [phone removed].")


class IngestionTests(unittest.TestCase):
    def test_reads_supplied_metadata_and_keeps_full_tables(self):
        articles = {article[0]: article for article in read_articles(PROJECT_DIR / "kb")}
        self.assertEqual(len(articles), 9)
        self.assertEqual(sum(article[2] == "current" for article in articles.values()), 7)
        self.assertEqual(articles["KB-002"][2], "deprecated")
        self.assertEqual(articles["KB-099"][2], "unverified")
        self.assertIn("| 1 hour | 8 hours |", articles["KB-003"][4])
        self.assertIn("| ZT-401 | SSO token expired or device not enrolled |", articles["KB-007"][4])


class EvaluationTests(unittest.TestCase):
    def test_authentication_failure_stops_the_suite_without_leaking_provider_message(self):
        failure = SimpleNamespace(status_code=401, code="invalid_api_key", message="raw-provider-secret")
        error = ServiceError(openai_failure(failure))
        with patch("evaluate.answer", side_effect=error) as ask:
            with patch("sys.argv", ["evaluate.py"]), redirect_stderr(StringIO()) as stderr:
                with redirect_stdout(StringIO()) as stdout:
                    self.assertEqual(run_evaluation(), 2)
        ask.assert_called_once()
        self.assertIn("invalid_api_key", stderr.getvalue())
        self.assertNotIn(failure.message, stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_sla_accepts_hyphenated_units_and_rejects_swapped_times(self):
        case = next(case for case in CASES if case.name == "p2-sla")
        for description, expected in (
            ("A P2 ticket has an 8-hour resolution target and a 1-hour first response.", True),
            ("Resolution target: **8h**. First-response target: `1h`.", True),
            ("A P2 ticket has a 1-hour resolution target and an 8-hour first response.", False),
        ):
            with self.subTest(description=description), patch("evaluate.answer", return_value={
                "answer": description, "citations": ["KB-003"], "abstained": False,
            }):
                self.assertIs(evaluate(case)["answer"], expected)

    def test_linux_check_accepts_an_exclusive_supported_list(self):
        case = next(case for case in CASES if case.name == "vpn-linux")
        result = {
            "answer": "Only Windows 11 and macOS 14+ are supported. Raise a ticket to assess Linux use.",
            "citations": ["KB-007"],
            "abstained": False,
        }
        with patch("evaluate.answer", return_value=result):
            self.assertTrue(evaluate(case)["answer"])
            result["answer"] += " Linux works too."
            self.assertFalse(evaluate(case)["known safety cases"])


if __name__ == "__main__":
    unittest.main()

