import pytest
from app.llm import BedrockLLM, SpendCapError, image_part


class FakeClient:
    def __init__(self, fail_first=False):
        self.calls, self.fail_first = [], fail_first

    def converse(self, **kw):
        self.calls.append(kw)
        if self.fail_first and len(self.calls) == 1:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow"},
                               "ResponseMetadata": {"HTTPStatusCode": 429}}, "Converse")
        return {"output": {"message": {"content": [{"toolUse": {"input": {"a": 1}}}]}},
                "usage": {"inputTokens": 1000, "outputTokens": 100}}


def mk(tmp_path, client, **kw):
    return BedrockLLM(str(tmp_path / "t.db"), client=client, sleep=lambda s: None, **kw)


def test_converse_forced_tool_and_trace(tmp_path):
    c = FakeClient()
    llm = mk(tmp_path, c)
    img = image_part(b"\xff\xd8abc")
    assert llm.call_json("s", "us.amazon.nova-lite-v1:0", "sys", "u", [img], {"type": "object"}) == {"a": 1}
    kw = c.calls[0]
    assert kw["toolConfig"]["toolChoice"] == {"tool": {"name": "out"}}
    assert kw["messages"][0]["content"][1]["image"]["format"] == "jpeg"
    assert llm.spend() == pytest.approx((1000 * 0.06 + 100 * 0.24) / 1e6)


def test_throttle_retried(tmp_path):
    c = FakeClient(fail_first=True)
    assert mk(tmp_path, c).call_json("s", "global.anthropic.claude-haiku-5-5", "s", "u", [], {}) == {"a": 1}
    assert len(c.calls) == 2


def test_cap_refuses(tmp_path):
    llm = mk(tmp_path, FakeClient(), cap=0.0)
    with pytest.raises(SpendCapError):
        llm.call_json("s", "us.amazon.nova-lite-v1:0", "s", "u", [], {})
