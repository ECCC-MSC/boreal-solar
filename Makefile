PIXI_CHECK := $(shell command -v pixi 2> /dev/null)
PIXI_DOT ?= $(PIXI_SSM)
PIXI_CMD := $(if $(PIXI_CHECK),pixi,. r.load.dot $(PIXI_DOT) && pixi)

.PHONY: test lint typecheck build-mojo bench conda-build conda-test test-publish test-publish-build index-channel ssm-package ssm-deploy clean help

test:
	$(PIXI_CMD) run -e dev test

lint:
	$(PIXI_CMD) run -e dev lint

typecheck:
	$(PIXI_CMD) run -e dev typecheck

build-mojo:
	$(PIXI_CMD) run -e dev build-mojo-ext

bench:
	$(PIXI_CMD) run -e dev bench

conda-build:
	$(PIXI_CMD) install -e packaging
	$(PIXI_CMD) run -e packaging conda-build

conda-test:
	BOREAL_SOLAR_PYTHON_VERSIONS="$${BOREAL_SOLAR_PYTHON_VERSIONS:-3.12 3.13 3.14}" $(PIXI_CMD) run -e packaging conda-test

test-publish:
	BOREAL_SOLAR_TEST_PUBLISH_SOURCE=prod $(PIXI_CMD) run -e packaging test-publish

test-publish-build:
	BOREAL_SOLAR_TEST_PUBLISH_SOURCE=build $(PIXI_CMD) run -e packaging test-publish

index-channel:
	$(PIXI_CMD) run -e packaging index-channel

ssm-package:
	$(PIXI_CMD) install -e packaging
	$(PIXI_CMD) run -e packaging ssm-package

ssm-deploy:
	$(PIXI_CMD) run -e packaging ssm-deploy

clean:
	@if [ -n "$$CI" ]; then \
		rm -rf .pixi .pixi-home .cache build dist; \
	else \
		$(PIXI_CMD) clean; \
		rm -rf build dist conda-recipe/recipe.yaml; \
	fi

help:
	@echo "test / lint / typecheck — editable pixi -e dev"
	@echo "build-mojo / bench"
	@echo "conda-build / conda-test / test-publish / ssm-package / ssm-deploy"
