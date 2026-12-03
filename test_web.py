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

    async def test_root_leads_to_the_browser_demo(self):
        response = await self.browser.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/docs")
