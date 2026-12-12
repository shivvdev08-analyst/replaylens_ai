# Ensures the project root is on sys.path so `import app...` works under pytest.
import os

# Tests must never call a real LLM provider, even if the developer's shell
# or .env configures one: force the deterministic rule-based judge.
os.environ["REPLAYLENS_JUDGE"] = "rule"
