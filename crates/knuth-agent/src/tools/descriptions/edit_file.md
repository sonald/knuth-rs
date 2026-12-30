Edit an existing text file. Copy expected_version (sha256:…) from the read_file result you used to decide the change. On conflict read again and reassess, never retry blindly.

- Put all changes for this file in one edits array, even a single change. All matches are against the original version. Separate calls using the same version can conflict.
- Each old_string must match exactly once unless replace_all=true. Include exact line endings and omit displayed line numbers. Matches must not overlap. Use an empty new_string to delete.
- Validation precedes the single write. Preserves detected encoding and BOM. Success returns the new version.
