from src.evidently_monitoring_example import create_drift_report
from src.run_training import run_training
from src.simulate_customers import run_simulation


def run_pipeline(
    new_customer_count: int = 10,
    generate_drift_report: bool = True,
) -> dict:
    training = run_training()
    simulation = run_simulation(new_customer_count=new_customer_count)

    result = {
        "training": training,
        "simulation": simulation,
    }

    if generate_drift_report:
        result["report"] = str(create_drift_report())

    return result


if __name__ == "__main__":
    print(run_pipeline())
