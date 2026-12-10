import argparse

def main():
    parser = argparse.ArgumentParser(description="Train English sign recognition models")
    parser.add_argument("--mode", choices=["static", "dynamic", "both"], default="both")
    args = parser.parse_args()
    if args.mode in ("static", "both"):
        from .train_static import main as train_static
        train_static()
    if args.mode in ("dynamic", "both"):
        from .train_dynamic import main as train_dynamic
        train_dynamic()

if __name__ == "__main__":
    main()
