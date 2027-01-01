import unittest
from unittest.mock import patch

from modules import llm_engine as ai


@patch("modules.llm_engine.genai.Client")
class GeminiTests(unittest.TestCase):
    def test_flash_default_and_report(self, client):
        generate = client.return_value.__enter__.return_value.models.generate_content
        generate.return_value.text = "Report"
        self.assertEqual(ai.generate_insights("profile", "test"), "Report")
        args = generate.call_args.kwargs
        self.assertEqual(args["model"], "gemini-3.8-flash")
        self.assertEqual(args["config"].thinking_config.thinking_level, "MEDIUM")

    def test_hydrogen_chat_and_validation(self, client):
        generate = client.return_value.__enter__.return_value.models.generate_content
        generate.return_value.text = "Answer"
        model = "gemini-4-hydrogen"
        self.assertTrue(ai.validate_api_key("test", model)[0])
        self.assertEqual(generate.call_args.kwargs["model"], model)
        history = [{"role": "user", "content": "question"}, {"role": "model", "content": "answer"}]
        ai.chat_with_data("follow up", history, "sample", "test", model)
        args = generate.call_args.kwargs
        self.assertEqual(args["model"], model)
        self.assertEqual(args["config"].thinking_config.thinking_level, "LOW")
        self.assertEqual([turn.role for turn in args["contents"]], ["user", "model", "user"])
        self.assertIn("sample", args["contents"][0].parts[0].text)
        self.assertEqual(args["contents"][-1].parts[0].text, "follow up")

    def test_failed_validation_does_not_echo_secrets(self, client):
        generate = client.return_value.__enter__.return_value.models.generate_content
        generate.side_effect = Exception("secret-key")
        ok, message = ai.validate_api_key("secret-key")
        self.assertFalse(ok)
        self.assertNotIn("secret-key", message)
