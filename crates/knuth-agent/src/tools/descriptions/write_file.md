Create a new UTF-8 file and missing parent directories. Omit overwrite and expected_version for creation. Existing files are protected.

Prefer edit_file for local changes. To replace an entire existing file, review the whole file first, set overwrite=true and copy expected_version from read_file. A version alone does not mean you have seen omitted lines. Supply the complete content including line endings. The detected encoding and BOM are preserved. On conflict read again and reassess. Success returns the new version.
