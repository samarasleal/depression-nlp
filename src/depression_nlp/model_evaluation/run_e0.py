"""Reproduce the preliminary baseline using its archived final predictions."""
import argparse
from .evaluate_predictions import evaluate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True, help="Original E0 CSV including its final predicted labels")
    parser.add_argument("--workbook", required=True)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    args = parser.parse_args()
    evaluate(args.annotations, args.predictions, experiment="E0", workbook=args.workbook, config=args.config)

if __name__ == "__main__":
    main()

