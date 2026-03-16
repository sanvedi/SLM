"""CLI entry point for the Maintenance Prediction SLM."""

import argparse
import json
import sys

from maintenance_slm.data_generator import generate_maintenance_data
from maintenance_slm.model import MaintenancePredictionModel
from maintenance_slm.train import compare_algorithms, train_and_evaluate


def cmd_train(args):
    """Train and evaluate the model."""
    result = train_and_evaluate(
        n_samples=args.samples,
        algorithm=args.algorithm,
        save_dir=args.output,
    )
    return result


def cmd_predict(args):
    """Load a trained model and predict for given sensor values."""
    model = MaintenancePredictionModel.load(args.model_dir)

    readings = {
        "operating_hours": args.operating_hours,
        "temperature_c": args.temperature,
        "vibration_mm_s": args.vibration,
        "pressure_psi": args.pressure,
        "rpm": args.rpm,
        "power_kw": args.power,
        "oil_quality": args.oil_quality,
        "equipment_age_years": args.equipment_age,
        "previous_failures": args.previous_failures,
    }

    result = model.predict_from_raw(readings)
    print("\n--- Prediction Result ---")
    print(f"  Maintenance Required: {'YES' if result['maintenance_required'] else 'NO'}")
    print(f"  Probability:          {result['probability']:.2%}")
    print(f"  Risk Level:           {result['risk_level']}")
    return result


def cmd_compare(args):
    """Compare all available algorithms."""
    return compare_algorithms(n_samples=args.samples)


def cmd_generate(args):
    """Generate and export synthetic maintenance data."""
    df = generate_maintenance_data(n_samples=args.samples)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} records -> {args.output}")
    print(f"Class distribution:\n{df['maintenance_required'].value_counts().to_string()}")


def main():
    parser = argparse.ArgumentParser(
        description="Maintenance Prediction SLM - Predict when equipment maintenance is required"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the maintenance prediction model")
    train_parser.add_argument("--samples", type=int, default=5000, help="Number of training samples")
    train_parser.add_argument(
        "--algorithm",
        choices=["gradient_boosting", "random_forest", "logistic_regression"],
        default="gradient_boosting",
        help="ML algorithm to use",
    )
    train_parser.add_argument("--output", default="models", help="Directory to save model artifacts")

    # Predict command
    pred_parser = subparsers.add_parser("predict", help="Predict maintenance from sensor readings")
    pred_parser.add_argument("--model-dir", default="models", help="Directory containing trained model")
    pred_parser.add_argument("--operating-hours", type=float, required=True)
    pred_parser.add_argument("--temperature", type=float, required=True, help="Temperature in Celsius")
    pred_parser.add_argument("--vibration", type=float, required=True, help="Vibration in mm/s")
    pred_parser.add_argument("--pressure", type=float, required=True, help="Pressure in PSI")
    pred_parser.add_argument("--rpm", type=float, required=True)
    pred_parser.add_argument("--power", type=float, required=True, help="Power consumption in kW")
    pred_parser.add_argument("--oil-quality", type=float, required=True, help="Oil quality index 0-1")
    pred_parser.add_argument("--equipment-age", type=float, required=True, help="Equipment age in years")
    pred_parser.add_argument("--previous-failures", type=int, required=True)

    # Compare command
    cmp_parser = subparsers.add_parser("compare", help="Compare all available algorithms")
    cmp_parser.add_argument("--samples", type=int, default=5000, help="Number of training samples")

    # Generate data command
    gen_parser = subparsers.add_parser("generate", help="Generate synthetic maintenance data")
    gen_parser.add_argument("--samples", type=int, default=5000, help="Number of records")
    gen_parser.add_argument("--output", default="data/maintenance_data.csv", help="Output CSV path")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "train": cmd_train,
        "predict": cmd_predict,
        "compare": cmd_compare,
        "generate": cmd_generate,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
