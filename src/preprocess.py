"""Entry point for producing independent cleaned source datasets."""

from .clean_data import build_clean_datasets, main


__all__ = ["build_clean_datasets", "main"]


if __name__ == "__main__":
    main()
