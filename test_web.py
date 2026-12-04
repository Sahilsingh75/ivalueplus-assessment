import unittest
from unittest.mock import patch

import httpx

from app import app
from rag import ServiceError


class WebDemoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        transport = httpx.ASGITransport(app=app)
        self.browser = httpx.AsyncClient(transport=transport, base_url="http://demo.test")
        self.addAsyncCleanup(self.browser.aclose)

    async def test_browser_route_returns_the_existing_answer_contract(self):
        expected = {"answer": "Use ZenTunnel.", "citations": ["KB-007"], "abstained": False}
        with patch("app.answer", return_value=expected) as ask:
            response = await self.browser.post("/api/answer", json={"question": "  What's the VPN?  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        ask.assert_called_once_with("What's the VPN?")

    async def test_empty_question_does_not_call_provider(self):
        with patch("app.answer") as ask:
            response = await self.browser.post("/api/answer", json={"question": "  "})
        self.assertEqual(response.status_code, 422)
        ask.assert_not_called()

    async def test_provider_error_returns_a_generic_service_error(self):
        with patch("app.answer", side_effect=ServiceError("private provider detail")):
            response = await self.browser.post("/api/answer", json={"question": "What is the VPN?"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private provider detail", response.text)

    async def test_root_opens_the_question_page_directly(self):
        response = await self.browser.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 200)
        self.assertIn("<form", response.text)
        self.assertIn("/demo-assets/demo.js", response.text)
        self.assertEqual(response.headers["referrer-policy"], "no-referrer")
        self.assertIn("connect-src 'self'", response.headers["content-security-policy"])

    async def test_browser_demo_assets_are_served(self):
        for path in ("/demo-assets/demo.css", "/demo-assets/demo.js"):
            with self.subTest(path=path):
                response = await self.browser.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.content)

    async def test_hosted_demo_blocks_requests_without_the_correct_token(self):
        with patch.dict("os.environ", {"VERCEL": "1", "DEMO_ACCESS_TOKEN": "demo-test-token"}, clear=True):
            with patch("app.answer") as ask:
                for headers in ({}, {"Authorization": "Bearer wrong-token"}):
                    response = await self.browser.post("/api/answer", json={"question": "What is the VPN?"}, headers=headers)
                    self.assertEqual(response.status_code, 401)
                ask.assert_not_called()

    async def test_hosted_demo_checks_configuration_before_calling_provider(self):
        with patch.dict("os.environ", {"VERCEL": "1"}, clear=True), patch("app.answer") as ask:
            question = {"question": "What is the VPN?"}
            response = await self.browser.post("/api/answer", json=question)
            self.assertEqual(response.status_code, 503)
            with patch.dict("os.environ", {"DEMO_ACCESS_TOKEN": "demo-test-token"}):
                response = await self.browser.post("/api/answer", json=question,
                                                   headers={"Authorization": "Bearer demo-test-token"})
                self.assertEqual(response.status_code, 503)
                self.assertIn("knowledge base is not configured", response.text)
            ask.assert_not_called()

    async def test_hosted_demo_calls_answer_with_correct_token_and_database(self):
        env = {"VERCEL": "1", "DEMO_ACCESS_TOKEN": "demo-test-token", "DATABASE_URL": "postgresql://demo.test/db"}
        expected = {"answer": "Use ZenTunnel.", "citations": ["KB-007"], "abstained": False}
        with patch.dict("os.environ", env, clear=True), patch("app.answer", return_value=expected) as ask:
            response = await self.browser.post("/api/answer", json={"question": "What is the VPN?"},
                                               headers={"Authorization": "Bearer demo-test-token"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        ask.assert_called_once_with("What is the VPN?")
