"""Run both requested analyses after prediction and reference freezes."""
import argparse

import review2
import review3

cli=argparse.ArgumentParser()
cli.add_argument('dataset',choices=['norman','jz'])
args=cli.parse_args()
review2.run(args.dataset)
review3.run(args.dataset)
