# Contributing to Rasteric

Thank you for considering contributing to Rasteric! We welcome contributions of all kinds.

## Getting Started

1. Fork the repository.
2. Clone your fork:
   ```bash
   git clone https://github.com/tnmthai/rasteric.git
   ```
3. Install in development mode:
   ```bash
   pip install -e ".[dev]"
   ```
4. Create a branch:
   ```bash
   git checkout -b my-feature
   ```

## Code Style

- Use `ruff` for linting: `ruff check .`
- Keep line length under 100 characters.
- Write docstrings for all public functions (NumPy style).

## Testing

- All tests go in `tests/`.
- Use `pytest` to run tests: `pytest`
- Add tests for any new functionality.
- Ensure existing tests pass before submitting.

## Submitting Changes

1. Push your branch to your fork.
2. Open a Pull Request against the `main` branch.
3. Describe your changes clearly in the PR description.
4. Ensure CI passes.

## Reporting Issues

- Use the [GitHub issue tracker](https://github.com/tnmthai/rasteric/issues).
- Include a minimal reproducible example when reporting bugs.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
