# General Guidance

## This File

Agents must not modify this file without explicit approval.

## File Reading Rules

- Use a dedicated file-reading or search tool when available. Otherwise,
  use read-only shell commands such as `rg`, `rg --files`, `sed -n`,
  `head`, `tail`, or `cat`. Never use Python to inspect text files.
- Use the dedicated `apply_patch` tool to create, edit, move, or delete
  hand-authored files, including tests. Do not write these files through
  shell redirection, heredocs, `sed -i`, or scripts.
- Run formatters in check mode and apply formatting fixes with
  `apply_patch`. Use shell commands to run tests, linters, and builds.
- If the dedicated edit tool is unavailable, say so before using a fallback. Never
  use python or other scripting language to bypass these requirements.


# SWIFTvis Guidance

- Support Python 3.11+.
- Ensure that any code is formatted correctly with `ruff check .` and `ruff format --check .`
- Do not use private functions unless instructed to. If a funciton is only used by a single
  caller, you do not need to separate it.
- Ensure that all functions are given appropriate numpy-style docstrings.
- `ty` should be used when possible.
- Ensure that the python library is appropraitely segmented by action type, e.g. CLI scripts
  should go in `cli/`, and other appropriate sub-modules should be created as required.
- We are not interested in maintaining a lock file.
- When editing shaders, consider both floating point precision and performance. Your goal is
  to produce performant and science-accurate visualizations.
- At all stages, we should preserve the input swiftsimio and swiftgalaxy datasets.
- Legacy code may be trimmed. If there are multiple ways of doing something in the library,
  tell me to make a decision on whether we should preserve both.
- Documentation is not important at this stage. You do not need to modify README.md unless
  there are significant interface changes.
- Interface over everything. Having a usable, grokkable, simple user experience is _always_
  our highest priority.

If ever in doubt, consider the Zen of Python:

```
The Zen of Python, by Tim Peters

Beautiful is better than ugly.
Explicit is better than implicit.
Simple is better than complex.
Complex is better than complicated.
Flat is better than nested.
Sparse is better than dense.
Readability counts.
Special cases aren't special enough to break the rules.
Although practicality beats purity.
Errors should never pass silently.
Unless explicitly silenced.
In the face of ambiguity, refuse the temptation to guess.
There should be one-- and preferably only one --obvious way to do it.
Although that way may not be obvious at first unless you're Dutch.
Now is better than never.
Although never is often better than *right* now.
If the implementation is hard to explain, it's a bad idea.
If the implementation is easy to explain, it may be a good idea.
Namespaces are one honking great idea -- let's do more of those!
```
