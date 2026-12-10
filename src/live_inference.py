import argparse

def main():
    argparse.ArgumentParser(description="Run webcam sign recognition").parse_args()
    from .predict import main as predict
    predict()

if __name__ == "__main__":
    main()
