# Makefile Quick Reference

## Most Common Commands

```bash
# Setup
make install-dev              # Install dev dependencies
make help                     # Show all available commands

# Testing
make test                     # Unit tests (with coverage) + integration tests
make test-fast                # Unit tests quickly (no coverage)
make test-integration         # Real Gradio server, mocked models
make test-ui                  # Test UI components only
make test-cli                 # Test CLI only
make test-e2e                 # GPU end-to-end tests (--e2e)

# Code Quality
make format                   # Format code with black
make format-check             # Check formatting
make quality                  # Run all quality checks

# Running
make run-ui                   # Launch web interface
make run-single SLIDE=x.svs OUTPUT=out/  # Process single slide
make run-batch CSV=s.csv OUTPUT=out/     # Process batch

# Docker
make docker-build             # Build image
make docker-run               # Run web UI in container
make docker-shell             # Shell into container

# Cleanup
make clean                    # Remove cache files
make clean-all                # Remove everything
```

## Development Workflow

```bash
# 1. Initial setup
make install-dev

# 2. Make changes to code
# ... edit files ...

# 3. Format and test
make format
make test

# 4. Before committing
make quality
make test-coverage

# 5. Optional: Install pre-commit hooks
make pre-commit-install
```

## Docker Workflow

```bash
# Build and test locally
make docker-build
make docker-run

# Process slides with Docker (the slide's / CSV's directory is mounted)
make docker-run-single SLIDE=path/to/my_slide.svs
make docker-run-batch CSV=path/to/settings.csv

# Push to registry (tags $(DOCKER_REGISTRY)/$(DOCKER_IMAGE_NAME):$(DOCKER_TAG))
make docker-push DOCKER_REGISTRY=myregistry.com
```

## CI/CD

```bash
# Run all CI checks
make ci-test                  # Tests + format check (fast)
make ci-test-strict           # Tests + format check + pylint (slow)
make ci-docker                # Build Docker for CI
```

## Tips

- Use `make help` to see all available commands
- Use `make test-specific TEST=path/to/test` for debugging
- Use `make test-verbose` to see print statements
- Use `make info` to see project information
- Pass variables on the command line to customize Docker (exported environment variables do not override the Makefile's `:=` assignments; `make docker-build` always tags `mskmind/mosaic:latest` via `build.sh`):
  ```bash
  make docker-build-no-cache DOCKER_TAG=v1.0.0
  make docker-push DOCKER_REGISTRY=myregistry.com DOCKER_TAG=v1.0.0
  ```
