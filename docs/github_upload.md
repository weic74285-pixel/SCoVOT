# Manual GitHub upload

Publish only the prepared source directory, including the selected model overview in `assets/`. Manuscript files, other manuscript figures, study H5AD files, trained weights, logs, local environments, and credentials are outside this release.

1. Create an empty GitHub repository using your own account and chosen repository name.
2. Open **Add file → Upload files** and upload the contents of the prepared source directory, including its source subdirectories.
3. Check that the repository root contains `README.md`, `pyproject.toml`, `LICENSE`, `NOTICE`, and `src/`. Do not upload the surrounding delivery folder or an archive containing private research files.
4. Review the upload list before committing. Browser uploads do not enforce a local `.gitignore`; excluded documents and data must also be absent from the selected files.
5. Commit the upload and inspect the rendered README and test workflow.

GitHub's [official upload guide](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository) describes browser upload limits and the same interface. The supplied `.gitignore` excludes research artifacts for later local Git use. A software DOI or repository URL can be added to `CITATION.cff` after it has actually been assigned.
