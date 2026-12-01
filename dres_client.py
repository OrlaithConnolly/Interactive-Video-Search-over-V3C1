import json
import os
import sys
import urllib.error
import urllib.request

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dres_config.json")


class DresClient:
    def __init__(self):
        self.config = None
        if os.path.exists(CONFIG):
            with open(CONFIG) as f:
                self.config = json.load(f)
        self.session = None
        self.evaluation_id = None

    @property
    def dry_run(self):
        return self.config is None

    def _call(self, method, path, body=None):
        url = self.config["server"].rstrip("/") + path
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json",
                                              "Accept": "application/json",
                                              "User-Agent": "Mozilla/5.0 (compatible; csc1103-dres-client/1.0)"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode() or "null")
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"DRES said {e.code}: {e.read().decode(errors='ignore')}")

    def login(self):
        user = self._call("POST", "/api/v2/login",
                          {"username": self.config["username"], "password": self.config["password"]})
        self.session = user["sessionId"]
        return user

    def evaluations(self):
        return self._call("GET", f"/api/v2/client/evaluation/list?session={self.session}")

    def pick_active_evaluation(self):
        wanted = (self.config or {}).get("evaluation")
        if wanted:
            match = [e for e in self.evaluations() if wanted in (e.get("id"), e.get("name"))]
            if not match:
                raise RuntimeError(f"No evaluation called {wanted!r} on the DRES server.")
            self.evaluation_id = match[0]["id"]
            return match[0]
        active = [e for e in self.evaluations() if e.get("status") == "ACTIVE"]
        if not active:
            raise RuntimeError("No active evaluation on the DRES server right now.")
        self.evaluation_id = active[0]["id"]
        return active[0]

    def submit(self, v3c_id, start_ms, end_ms):
        body = {"answerSets": [{"answers": [{
            "mediaItemName": v3c_id,
            "start": int(start_ms),
            "end": int(end_ms),
        }]}]}
        if self.dry_run:
            return {"dryRun": True, "wouldSend": body}
        if self.session is None:
            self.login()
        if self.evaluation_id is None:
            self.pick_active_evaluation()
        return self._call("POST", f"/api/v2/submit/{self.evaluation_id}?session={self.session}", body)


if __name__ == "__main__":
    client = DresClient()
    if client.dry_run:
        print("No dres_config.json found, so this is a dry run.")
    if len(sys.argv) == 5:
        if client.config is not None:
            client.config["evaluation"] = sys.argv[1]
        print(client.submit(sys.argv[2], sys.argv[3], sys.argv[4]))
    elif len(sys.argv) == 4:
        print(client.submit(sys.argv[1], sys.argv[2], sys.argv[3]))
    elif not client.dry_run:
        print("Logged in as:", client.login().get("username"))
        for e in client.evaluations():
            print(e.get("id"), e.get("name"), e.get("status"))
