"""Run the editing pipeline for one source image and instruction."""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c3edit_agent.runner import load_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--case-id', type=int, default=0)
    args = parser.parse_args()
    pipeline = load_pipeline(args.config)
    pipeline.client.begin_batch()
    print(pipeline.run(args.image, args.instruction, args.case_id))
    pipeline.client.finish_batch()
if __name__ == '__main__':
    main()
