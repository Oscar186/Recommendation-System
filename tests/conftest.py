
from pathlib import Path

import pytest

from src.data.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
CONTRACT_PATH = PROJECT_ROOT / "configs" / "data_contract.yaml"
REPORT_PATH = PROJECT_ROOT / "reports" / "smoke_test_validation.csv"


@pytest.fixture(scope="session")
def datasets():

    result = run_pipeline(
        data_dir=DATA_DIR,
        contract_path=CONTRACT_PATH,
        report_path=REPORT_PATH,
    )

    assert result["status"] == "PASSED", (
        "Data validation failed:\n"
        f"{result['issues']}"
    )

    return result["datasets"]
