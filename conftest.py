# Ensures the project root is on sys.path so `import app...` works under pytest.
import os

# Tests must never call a real LLM provider, even if the developer's shell
# or .env configures one: force the deterministic rule-based judge.
os.environ["REPLAYLENS_JUDGE"] = "rule"
# Likewise pin API-key auth off; auth tests pass a key explicitly.
os.environ["REPLAYLENS_API_KEY"] = ""
# Pin secret/PII redaction on (its default); redaction tests opt out
# explicitly via create_app(redaction=False).
os.environ["REPLAYLENS_REDACTION"] = "on"
# Pin webhook alerts off; alert tests pass a URL + fake transport explicitly.
os.environ["REPLAYLENS_ALERT_WEBHOOK_URL"] = ""
