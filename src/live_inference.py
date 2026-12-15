import argparse
from . import config as c

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--profile",default="english")
    parser.add_argument("--features",choices=["coordinates","advanced","sign"],default=c.DEFAULT_FEATURES)
    parser.add_argument("--dynamic-model",choices=["tcn","lstm"],default="tcn")
    parser.add_argument("--mode",choices=["static","dynamic"])
    parser.add_argument("--no-rules",action="store_true",help="Compare AI-only live inference")
    args=parser.parse_args()
    from .predict import main as run
    run(args.profile,args.features,args.dynamic_model,args.mode,args.no_rules)

if __name__=="__main__": main()
