"""Render a single novel view."""

from src.inference import arguments, run

if __name__ == "__main__":
    run(arguments().parse_args())
