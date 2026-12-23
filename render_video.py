"""Encode the source once and move a pinhole camera smoothly to the requested pose."""

from src.inference import arguments, run

if __name__ == "__main__":
    run(arguments(video=True).parse_args(), video=True)
