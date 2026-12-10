import argparse
from .config import STATIC_LETTERS, DYNAMIC_LETTERS

def main():
    parser = argparse.ArgumentParser(description="Collect English sign language samples")
    parser.add_argument("--mode", choices=["static", "dynamic"])
    args = parser.parse_args()
    mode = args.mode or input("Collection mode (static/dynamic): ").strip().lower()
    if mode not in ("static", "dynamic"):
        parser.error("Choose static or dynamic")
    print("Letters:", " ".join(STATIC_LETTERS if mode == "static" else DYNAMIC_LETTERS))
    from .collect import collect
    collect(mode == "dynamic")

if __name__ == "__main__":
    main()
