"""Exercise the workflow's Python step with simulated GitHub and webhook responses."""

import io
import json
import os
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import yaml


WORKFLOW = Path(__file__).parents[1] / "workflows" / "notify-core-devs.yml"
STEP = yaml.safe_load(WORKFLOW.read_text())["jobs"]["notify"]["steps"][0]
WEBHOOK = "https://example.invalid/private"
REACTIONS = "issues/comments/42/reactions"
SHA = "a" * 40


class NotificationTests(unittest.TestCase):
    """Verify the order of writes and sends for one eligible PR across repeated scans."""

    def setUp(self):
        self.calls = []
        self.marker = False
        self.fail_write = None
        self.delivery_error = None

    def github(self, args, **kwargs):
        """Keep reaction state across scans, even if the initial GET is stale."""
        path = args[2].removeprefix("repos/org/repo/").split("?")[0]
        if "--method" in args:
            method = args[args.index("--method") + 1]
            self.calls.append(method)
            if self.fail_write == method:
                raise subprocess.CalledProcessError(1, args)
            if method == "POST":
                self.assertEqual(path, REACTIONS)
                self.assertIn("--include", args)
                self.assertIn("content=eyes", args)
                status = "200 OK" if self.marker else "201 Created"
                self.marker = True
                return f'HTTP/2.0 {status}\nContent-Type: application/json\n\n{{"id": 37}}'
            self.assertEqual((method, path), ("DELETE", REACTIONS + "/37"))
            self.marker = False
            return ""  # HTTP 204

        pr = {"number": 7, "state": "open", "draft": False, "title": "Example",
              "head": {"sha": SHA}, "base": {"ref": "main"}}
        receipt = {"id": 42, "user": {"type": "Bot", "login": "chatgpt-codex-connector[bot]"},
                   "body": f"Codex Review: Didn't find any major issues.\n**Reviewed commit:** `{SHA[:10]}`"}
        return json.dumps({
            "pulls": [[pr]],
            "pulls/7": pr,
            "issues/7/comments": [[receipt]],
            REACTIONS: [[]],  # Deliberately hide the marker from the initial check.
            f"commits/{SHA}/check-runs": [{"check_runs": [{"status": "completed", "conclusion": "success"}]}],
            "actions/runs": [{"workflow_runs": []}],
            f"commits/{SHA}/status": [{"total_count": 0, "statuses": []}],
            "rules/branches/main": [[]],
        }[path])

    def send(self, request, **kwargs):
        self.calls.append("send")
        if self.delivery_error:
            raise self.delivery_error
        response = io.BytesIO(b"ok")
        response.status = 200
        return response

    def scan(self, *, preview=False, failure=False):
        """Run one scan without real credentials or network calls."""
        env = {"GITHUB_REPOSITORY": "org/repo", "NOTIFY_CORE_DEVS_WEBHOOK_URL": "" if preview else WEBHOOK}
        output = io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            redirect_stdout(output),
            patch("subprocess.check_output", self.github),
            patch("urllib.request.urlopen", self.send),
            patch("time.sleep"),
        ):
            if failure:
                with self.assertRaises(SystemExit) as error:
                    exec(STEP["run"], {})
                self.assertEqual(error.exception.code, 1)
            else:
                exec(STEP["run"], {})
        self.assertNotIn(WEBHOOK, output.getvalue())
        return output.getvalue()

    def test_preview_has_no_side_effects(self):
        self.assertIn("would notify", self.scan(preview=True))
        self.assertEqual(self.calls, [])

    def test_denied_reaction_prevents_delivery(self):
        self.fail_write = "POST"
        self.assertIn("No message sent", self.scan(failure=True))
        self.assertEqual(self.calls, ["POST"])

    def test_existing_marker_blocks_repeat_even_with_stale_list(self):
        self.scan()
        self.scan()
        self.assertEqual(self.calls, ["POST", "send", "POST"])

    def test_rejection_releases_only_new_marker_and_allows_retry(self):
        self.delivery_error = HTTPError(WEBHOOK, 429, "Retry later", {}, None)
        self.scan(failure=True)
        self.delivery_error = None
        self.scan()
        self.assertEqual(self.calls, ["POST", "send", "DELETE", "POST", "send"])

    def test_refused_connection_releases_marker(self):
        self.delivery_error = URLError(ConnectionRefusedError())
        self.scan(failure=True)
        self.assertEqual(self.calls, ["POST", "send", "DELETE"])

    def test_lost_response_keeps_marker(self):
        self.delivery_error = TimeoutError(WEBHOOK)
        self.assertIn("Delivery uncertain", self.scan(failure=True))
        self.scan()
        self.assertEqual(self.calls, ["POST", "send", "POST"])

    def test_cleanup_failure_reports_reaction_and_prevents_replay(self):
        self.fail_write = "DELETE"
        self.delivery_error = HTTPError(WEBHOOK, 400, "Rejected", {}, None)
        self.assertIn("Could not remove reaction 37", self.scan(failure=True))
        self.scan()
        self.assertEqual(self.calls, ["POST", "send", "DELETE", "POST"])
