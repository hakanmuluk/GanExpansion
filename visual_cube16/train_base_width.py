"""Use the published RGB base trainer at a declared action-network width."""

import argparse
from functools import partial
import sys

from . import train


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--action-width", type=int, choices=(384, 768), required=True)
    parser.add_argument("--wide-base-vision", action="store_true")
    args, canonical = parser.parse_known_args()
    assert canonical[canonical.index("--task") + 1] == "base"
    build = partial(train.BasePolicy, action_hidden=args.action_width)
    if args.wide_base_vision:
        from visual_object_diagnostic16.train_wide_skill_vision import widen

        def wide(*positional, **keywords):
            policy = build(*positional, **keywords)
            policy.vision = widen(policy.vision)
            policy.visual_precision = policy.vision.precision
            return policy

        train.BasePolicy = wide
    else:
        train.BasePolicy = build
    sys.argv = [sys.argv[0], *canonical]
    train.main()


if __name__ == "__main__":
    main()
