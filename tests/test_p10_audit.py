import json
from pathlib import Path


def test_p10_audit_is_machine_readable():
    path = Path(__file__).parents[1] / "reports" / "p8_p9_forensic_audit.json"
    findings = json.loads(path.read_text(encoding="utf-8"))
    assert len(findings) >= 5
    assert any(finding["finding_id"] == "P10-AUD-001" for finding in findings)
    assert any(finding["finding_id"] == "P10-AUD-004" for finding in findings)
