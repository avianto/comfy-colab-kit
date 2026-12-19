from gate.colab import parse_ccu_balance, parse_ccu_rate, parse_sessions


def test_parse_sessions_cli_075():
    out = ("[comfy] gpu-l4-s-abc | Hardware: NVIDIA L4 | Shape: Standard | Variant: GPU\n"
           "[?] gpu-t4-s-xyz | Hardware: T4 | Shape: Standard | Variant: GPU\n")
    assert parse_sessions(out) == ["comfy", "?"]


def test_parse_sessions_empty():
    assert [] == parse_sessions("[colab] No active sessions found on server.\n")


def test_parse_usage():
    assert parse_ccu_balance("Current balance: 199.83 compute units\nUsage rate: 0.00/hr\n") == 199.83


def test_parse_usage_rate():
    assert parse_ccu_rate("Current balance: 37.82 compute units\nUsage rate: 2.73/hr\n") == 2.73
    assert parse_ccu_rate('{"currentBalance": 37.82, "consumptionRateHourly": 13.1}') == 13.1
    assert parse_ccu_rate("Current balance: 37.82 compute units\n") is None
