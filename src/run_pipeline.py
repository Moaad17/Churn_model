import json
import os
from urllib.request import Request, urlopen

from src.evidently_monitoring_example import create_drift_report
from src.prepare_monitoring_data import prepare_monitoring_data
from src.run_training import run_training
from src.simulate_customers import run_simulation


def reload_api_model(api_url: str | None = None) -> dict:
    """Ask the running API to load the newly promoted champion."""
    api_url = api_url or os.environ.get(
        "API_URL",
        "http://127.0.0.1:8000",
    )
    request = Request(
        f"{api_url.rstrip('/')}/reload",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def run_pipeline(
    new_customer_count: int = 10,
    generate_drift_report: bool = True,
) -> dict:
    simulation = run_simulation(new_customer_count=new_customer_count)
    result = {
        "simulation": simulation,
    }

    if generate_drift_report:
        monitoring_data = prepare_monitoring_data()
        drift = create_drift_report()
        result["monitoring_data"] = monitoring_data
        result["drift"] = drift

        if drift["dataset_drift"]:
            training = run_training()
            result["training"] = training
            if training["promoted"]:
                result["api_reload"] = reload_api_model()
    else:
        result["training"] = run_training()

    return result


if __name__ == "__main__":
    print(run_pipeline())
