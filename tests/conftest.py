import os

# Production defaults to Bedrock. Tests that build clients directly must never reach AWS, so the suite runs
# on the OpenAI-shaped client unless a test picks Bedrock itself (tests/test_bedrock.py uses fake clients).
os.environ.setdefault("LLM_PROVIDER", "openai")
