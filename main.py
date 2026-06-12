from src.data_collector import save_raw_data
from src.feature_engineering import build_features
from src.labeling import build_labeled_dataset
from src.train_model import train_lightgbm
from src.backtest import run_backtest
from src.evaluate import evaluate_trades


def main():
    print("\n========== TRB AI Quant MVP ==========")

    print("\n[1/6] Downloading market data...")
    save_raw_data()

    print("\n[2/6] Building features...")
    build_features()

    print("\n[3/6] Building labels...")
    build_labeled_dataset()

    print("\n[4/6] Training model...")
    train_lightgbm()

    print("\n[5/6] Running backtest...")
    run_backtest()

    print("\n[6/6] Evaluating results...")
    evaluate_trades()

    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()