.. highlight:: shell

============
Contributing
============

Contributions are welcome, and they are greatly appreciated! Every
little bit helps, and credit will always be given.

You can contribute in many ways:

Types of Contributions
----------------------

Report Bugs
~~~~~~~~~~~

Report bugs at https://github.com/dfd/sktutor/issues.

If you are reporting a bug, please include:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

Fix Bugs
~~~~~~~~

Look through the GitHub issues for bugs. Anything tagged with "bug"
and "help wanted" is open to whoever wants to implement it.

Implement Features
~~~~~~~~~~~~~~~~~~

Look through the GitHub issues for features. Anything tagged with "enhancement"
and "help wanted" is open to whoever wants to implement it.

Write Documentation
~~~~~~~~~~~~~~~~~~~

sktutor could always use more documentation, whether as part of the
official sktutor docs, in docstrings, or even on the web in blog posts,
articles, and such.

Submit Feedback
~~~~~~~~~~~~~~~

The best way to send feedback is to file an issue at https://github.com/dfd/sktutor/issues.

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement.
* Remember that this is a volunteer-driven project, and that contributions
  are welcome :)

Get Started!
------------

Ready to contribute? Here's how to set up `sktutor` for local development.

1. Fork the `sktutor` repo on GitHub.
2. Clone your fork locally::

    $ git clone git@github.com:your_name_here/sktutor.git

3. Install `uv`_, then install your local copy and the development tools into
   a virtualenv. uv creates the virtualenv in ``.venv``::

    $ cd sktutor/
    $ uv sync

4. Create a branch for local development::

    $ git checkout -b name-of-your-bugfix-or-feature

   Now you can make your changes locally.

5. When you're done making changes, check that your changes pass the style and
   type checks and the tests, including testing the other supported versions of
   Python, scikit-learn and pandas::

    $ make lint
    $ make typecheck
    $ make test
    $ make test-matrix

   uv downloads any versions of Python that you don't have. GitHub Actions runs
   the same commands. Please don't run ``ruff format``, since it would restyle
   all of the code.

6. Commit your changes and push your branch to GitHub::

    $ git add .
    $ git commit -m "Your detailed description of your changes."
    $ git push origin name-of-your-bugfix-or-feature

7. Submit a pull request through the GitHub website.

.. _uv: https://docs.astral.sh/uv/getting-started/installation/

Pull Request Guidelines
-----------------------

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. If the pull request adds functionality, the docs should be updated. Put
   your new functionality into a function with a docstring, and add the
   feature to the list in README.rst.
3. The pull request should work for all of the versions listed in
   ``scripts/test_env.sh``. Check
   https://github.com/dfd/sktutor/actions
   and make sure that the tests pass for all of them.
4. All pull requests should be made to the `master` branch.

Tips
----

To run a subset of tests::

    $ uv run pytest tests/test_pipeline.py

To run the tests on one set of versions::

    $ make test-row-oldest

Releasing
---------

For maintainers. GitHub Actions uploads the package, so passwords and tokens
for PyPI aren't needed.

1. Update the version, which also updates ``uv.lock``::

    $ uv version --bump minor

2. Add the version and date to ``HISTORY.rst``, and merge to `master`.
3. To try it on TestPyPI first, run the "Release" workflow from `master` on the
   Actions page on GitHub.
4. Push a tag with the same name as the version::

    $ git tag -a 0.3.0 -m "0.3.0"
    $ git push origin 0.3.0

5. When the tests have passed, approve the upload to PyPI on the Actions page.
