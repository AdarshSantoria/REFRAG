# Contributing to REFRAG

We love your input! We want to make contributing to REFRAG as easy and transparent as possible, whether it's:

- Reporting a bug
- Discussing the current state of the code
- Submitting a fix
- Proposing new features
- Becoming a maintainer

## Development Process

We use GitHub to host code, to track issues and feature requests, as well as accept pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Make sure your code lints.
6. Issue that pull request!

## Pull Request Process

1. Update the README.md with details of changes to the interface, if applicable.
2. Update the docs/ with any new documentation or changes to existing docs.
3. The PR will be merged once you have the sign-off of at least one other developer.

## Any Contributions You Make Will Be Under the MIT Software License

In short, when you submit code changes, your submissions are understood to be under the same [MIT License](http://choosealicense.com/licenses/mit/) that covers the project. Feel free to contact the maintainers if that's a concern.

## Report Bugs Using GitHub's [Issue Tracker](https://github.com/yourusername/refrag/issues)

We use GitHub issues to track public bugs. Report a bug by [opening a new issue](https://github.com/yourusername/refrag/issues/new); it's that easy!

## Write Bug Reports with Detail, Background, and Sample Code

**Great Bug Reports** tend to have:

- A quick summary and/or background
- Steps to reproduce
  - Be specific!
  - Give sample code if you can.
- What you expected would happen
- What actually happens
- Notes (possibly including why you think this might be happening, or stuff you tried that didn't work)

## Use a Consistent Coding Style

* Use Black for Python code formatting
* Use type hints for function arguments and return values
* Follow PEP 8 guidelines
* Write docstrings for all public functions and classes

## Code Review Process

The core team looks at Pull Requests on a regular basis. After feedback has been given we expect responses within two weeks. After two weeks we may close the PR if it isn't showing any activity.

## Community

Discussions about the project take place on this repository's [Issues](https://github.com/yourusername/refrag/issues) and [Pull Requests](https://github.com/yourusername/refrag/pulls) sections. Anybody is welcome to join these conversations.

## Testing

We use pytest for our test suite. To run tests:

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_encoder.py

# Run with coverage report
pytest --cov=refrag tests/
```

### Writing Tests

- Place tests in the `tests/` directory
- Name test files with `test_` prefix
- Use descriptive test function names
- Include both positive and negative test cases
- Add docstrings to test functions

Example:

```python
def test_compression_policy():
    """Test that compression policy selects appropriate ratios."""
    policy = SelectiveCompressionPolicy(...)
    
    # Test with important content
    ratios = policy(important_chunks)
    assert torch.all(ratios > 0.5)
    
    # Test with less important content
    ratios = policy(unimportant_chunks)
    assert torch.all(ratios < 0.5)
```

## Documentation

We use Google-style docstrings for Python code. Example:

```python
def function_name(arg1: type1, arg2: type2) -> return_type:
    """Short description.
    
    Longer description if needed.
    
    Args:
        arg1: Description of arg1
        arg2: Description of arg2
        
    Returns:
        Description of return value
        
    Raises:
        ErrorType: Description of error condition
    """
    pass
```

## License

By contributing, you agree that your contributions will be licensed under its MIT License.
