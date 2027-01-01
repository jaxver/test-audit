# Parity notes: Python reference and Rust port

The Rust binary is a port of `testaudit.py` and uses tree-sitter for Python, C#, TypeScript/TSX, and Rust parsing.
This file records intentional parser/implementation differences.

## Python rules parity

- **Syntax errors.** Both implementations skip a file with a syntax error. The Python reference
  uses CPython `ast.parse`; the Rust port skips a file when the tree-sitter Python tree has an
  error node. Because tree-sitter's grammar and CPython's parser are from different projects,
  a recently added Python syntax form can be accepted by one and rejected by the other. On a
  real checkout, such a file is skipped instead of producing findings.
- **Encoding.** `utf-8-sig` input is accepted by both (the Rust port strips a UTF-8 BOM and
  decodes invalid bytes lossily). Non-UTF-8 source encodings declared via `# coding:` are not
  decoded differently from the reference's `errors="replace"` read.
- **CST to AST normalisation.** The Rust port builds an AST-like tree from the tree-sitter CST:
  parenthesised expressions are transparent, chained assignments are flattened, boolean
  operators are flattened only where CPython flattens them (parentheses are respected), and
  negative numeric literals are `UnaryOp(USub, Constant)` like `ast`. Comprehensions, match
  statements, loops and `try` are kept as generic traversal nodes whose children preserve all
  names/calls/attributes; the rules only inspect the AST node kinds they care about.
- **String literals.** The Rust port decodes Python string prefixes, quotes, common escapes and
  f-string interpolations enough to recover literal text, paths, decorator names and negative
  words. Exotic escape/bytes details and the exact segmentation of f-string `Constant` pieces
  can differ from CPython's `ast.JoinedStr`; this only affects negative-word matching or literal
  equality checks on unusual literals.
- **`ast.unparse` on `len()` comparisons.** The reference calls `ast.unparse` for the right
  side of a `len` comparison. The Rust port only needs the literal spellings `0` and `-1`, so it
  implements a small unparser for constants/unary operators; other expressions cannot satisfy
  the always-true test in either implementation.
- **Large integer literals.** Integers are stored in `i64`; literals outside that range fall
  back to a best-effort parse. Such literals only matter for equality/range checks on constants.
- **Traversal order.** Tree traversal is breadth-first like `ast.walk`, and child lists follow
  the AST field order for the constructs used by the rules. Generic clauses (`match`, `while`,
  `with` items, etc.) may visit children in a slightly different order than CPython's AST, which
  can only affect early-return order in `production_reach` (the resulting category is the same
  unless two different production/grep signals are found in the same test).
- **Standard-library roots.** The Python reference uses `sys.stdlib_module_names` of the Python
  interpreter running it. The Rust port embeds the Python 3.12 standard-library top-level
  module list (plus the reference's explicit extra roots). A checkout importing a module added
  or removed in another Python minor version may classify that import differently.

## `--dump-pairs` and `--model-endpoint`

The Python reference does not implement these two features; their contract is `SPEC.md`. `--model-tier` (`fast|cascade|deep`), `--neural-model-dir`, and `--suite-rollup` are likewise Rust-only extensions; the optional v3.2 neural weights are documented in `README.md`.

- `test_id` uses the existing report naming (`func` or `Class::method` for Python,
  `Class::Method` for C#). C# spans start at the method declaration (including attributes);
  Python spans start at the decorator when present, otherwise at `def`.
- Normalised code removes comment byte ranges and Python docstring statements, and replaces
  every occurrence of the original test method name with `test_fn`. Whitespace left where a
  comment or docstring was removed is preserved rather than reformatted.
- Python SUT resolution follows imports (absolute and relative), `__init__.py` re-exports,
  class constructors assigned to variables or `self.x`, methods on those, and the calls made by
  setup methods, fixtures and helpers the test reaches. A module outside the test's own parent
  directories resolves through the repo's import roots (`src/`, directories above packages),
  and only when one root is the closest. C# resolution follows usings,
  field/property types, `new T(...)` inferred assignments in field initialisers,
  constructors, `[SetUp]` methods and test bodies, partial-class method tables, static calls
  and expression-bodied members.
- Local helper discovery is heuristic: same-file functions/methods and nearest `conftest.py`
  functions/fixtures whose name or body looks assertion-related, transitively. Imported helper
  modules are followed when directly named. Dynamic calls whose receiver type cannot be
  inferred are not resolved to SUT symbols.
- C# files are parsed once for the symbol index and test extraction; syntax errors in a C#
  file can yield partial index entries from tree-sitter recovery, whereas malformed Python test
  files are skipped. The model endpoint strictly validates the response schema and treats any
  transport/HTTP/schema error as exit code 2.
