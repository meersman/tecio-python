# Makefile for Sphinx documentation

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
PYTHON        ?= python
SOURCEDIR     = .
BUILDDIR      = _build

# Copy demo markdown + images into docs/demos/ before building
.PHONY: html clean help examples
html:
	@$(SPHINXBUILD) -b html "$(SOURCEDIR)" "$(BUILDDIR)/html" $(SPHINXOPTS)
	@echo "Build finished. HTML pages are in $(BUILDDIR)/html."

examples:
	$(PYTHON) _examples/run_examples.py

clean:
	rm -rf $(BUILDDIR) _autosummary/ api/cli/ api/readers/ api/writers api/dataset/ plugins/reader/ plugins/writer/

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS)
