"""Documentation-only lexical refinements for Python code examples.

Pygments parses Python syntax but emits ordinary identifier tokens for many
calls and member accesses. Retag only those identifiers using nearby tokens
and naming conventions. This is presentation, not type or scope analysis.
"""

from pygments.filter import Filter
from pygments.lexers import PythonConsoleLexer, PythonLexer
from pygments.token import Name, Text


class PythonNamesFilter(Filter):
    """Distinguish common identifier roles without altering the source text."""

    def filter(self, lexer, stream):
        """Retag identifiers while preserving every source character.

        Args:
            lexer: Lexer supplying the input tokens.
            stream: Iterable of Pygments token-value pairs.

        Yields:
            Token-value pairs with refined identifier types.
        """
        tokens = list(stream)

        # Find the following non-whitespace token in one backward pass.
        following = [None] * len(tokens)
        next_value = None
        for i in range(len(tokens) - 1, -1, -1):
            token, value = tokens[i]
            following[i] = next_value
            if token not in Text or value.strip():
                next_value = value

        previous = None
        for i, (token, value) in enumerate(tokens):
            if token is Name:
                if len(value) > 1 and value.isupper():
                    token = Name.Constant
                elif (
                    value[:1].isupper()
                    and "_" not in value
                    and any(char.islower() for char in value)
                ):
                    token = Name.Class
                elif following[i] == "(":
                    token = Name.Function
                elif previous in ("(", ",") and following[i] == "=":
                    token = Name.Variable
                elif previous == ".":
                    token = Name.Attribute
            yield token, value
            if token not in Text or value.strip():
                previous = value


class TecioPythonLexer(PythonLexer):
    """The standard Python lexer with additional identifier highlighting."""

    def __init__(self, **options):
        """Initialize the lexer and attach the identifier filter."""
        super().__init__(**options)
        self.add_filter(PythonNamesFilter())


class TecioPythonConsoleLexer(PythonConsoleLexer):
    """Apply the same refinement to the input side of doctest examples."""

    def __init__(self, **options):
        """Initialize the lexer and attach the identifier filter."""
        super().__init__(**options)
        self.add_filter(PythonNamesFilter())


def setup(app):
    """Register the lexers for Sphinx source blocks.

    Args:
        app: Sphinx application.

    Returns:
        Extension metadata and parallel-build compatibility.
    """
    app.add_lexer("python", TecioPythonLexer)
    app.add_lexer("pycon", TecioPythonConsoleLexer)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
