=======
History
=======

0.3.0 (2026-12-30)
------------------

Supported versions:

* Python 3.9 to 3.15, scikit-learn 1.0 to 1.10, and pandas 1.3 to 3.1.
* Results should match 0.2.3 on all of these versions, except for the changes
  below. With pandas 3, text columns that are loaded as ``str`` stay ``str``.

Changes that may affect your results:

* ``GroupByImputer`` now imputes when ``group`` is a list with one column.
  Before, it left the missing values without giving an error.
* ``clone`` now keeps the options for ``DummyCreator`` and ``StandardScaler``,
  and works with ``ValueReplacer``. Scores from ``cross_val_score`` and
  ``GridSearchCV`` may change, since both use ``clone``.
* ``set_params`` now works for ``DummyCreator``, ``FactorLimiter``,
  ``GroupByImputer``, ``PolynomialFeatures``, ``StandardScaler`` and
  ``ValueReplacer``.
* ``GroupByImputer`` with ``median`` and no groups doesn't change text columns
  that contain numbers.

Other changes:

* ``ValueReplacer.mapper`` is ``None`` when ``inverse_mapper`` is used.
* ``GroupByImputer.mapper`` doesn't include unused categories, and
  ``impute_type`` stays as ``'most_frequent'`` when that is what was passed.
* ``FactorLimiter`` raises a ``ValueError`` when it isn't given any factors.
* ``TextContainsDummyExtractor`` gives 0 for missing text when there is only
  one pattern, instead of an error.
* ``BoxCoxTransformer.transform`` doesn't change the DataFrame passed to it.
* ``TypeExtractor.fit`` accepts ``y``.
* ``ColumnNameCleaner``, ``TypeExtractor`` and ``SklearnPandasWrapper`` don't
  print anything.

0.1.0 (2017-05-14)
------------------

* First release on PyPI.
