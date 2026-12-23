"""The offline client never contacts a provider. Live use requires explicit opt-in."""
import json
import os
import time
import urllib.request
import urllib.error
import urllib.parse


class Offline:
    def __init__(self, out=None):
        self.out = out

    def complete(self, messages):
        # Deterministic exercise of the response parser, NOT a language model.
        data = json.loads(messages[1]["content"])
        if self.out is not None:
            path = self.out / ("example_" + data["phase"] + ".json")
            if not path.exists():
                path.write_text(json.dumps(messages, indent=2), encoding="utf-8")
        return json.dumps(data["response_format"]), None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("LLM endpoint attempted a redirect")


class Live:
    def __init__(self):
        self.endpoint = os.environ["LLM_ENDPOINT"]
        u = urllib.parse.urlsplit(self.endpoint)
        if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment:
            raise ValueError("Use a trusted HTTPS chat/completions URL without credentials")
        if not os.environ.get("LLM_API_KEY"):
            raise ValueError("Set LLM_API_KEY for live use")
        self.calls = self.tokens = 0

    def complete(self, messages):
        body = dict(model="GLM-5.3-flash", temperature=0.7, max_tokens=32768,
                    reasoning_effort="low", stream=False, messages=messages)
        req = urllib.request.Request(self.endpoint, json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + os.environ["LLM_API_KEY"]})
        for attempt in range(3):
            self.calls += 1
            try:
                with urllib.request.build_opener(NoRedirect()).open(req, timeout=300) as response:
                    result = json.load(response)
                self.last_response_metadata = {"tokens": (result.get("usage") or {}).get("total_tokens")}
                self.tokens += self.last_response_metadata["tokens"] or 0
                return result["choices"][0]["message"]["content"], None
            except urllib.error.HTTPError as err:
                if err.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"Provider returned HTTP {err.code}") from None
            except (TimeoutError, urllib.error.URLError):
                if attempt == 2:
                    raise RuntimeError("LLM connection failed") from None
            time.sleep(2**attempt)
