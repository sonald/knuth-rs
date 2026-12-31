Read a numbered range of text (UTF-8, UTF-16 or GB18030) and the SHA-256 version of the full original bytes, including BOM and line endings.

- Paths may be absolute or relative to the process working directory. Offset is 1-based, limit defaults to 200 lines. File size limit is 32 MiB. For long results, follow read_output with the supplied output_id or select fewer lines.
- Copy the entire sha256:… value into expected_version for edits. Line numbers are display-only. Match the indicated line endings.
- A version identifies content, not how much you saw. Read the relevant ranges before editing. A partial or truncated response can omit important content.
