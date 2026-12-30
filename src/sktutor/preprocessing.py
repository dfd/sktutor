# -*- coding: utf-8 -*-
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import (
    StandardScaler as ScikitStandardScaler,
    PolynomialFeatures as SkPolynomialFeatures
)
import numpy as np
from sktutor.utils import (dict_with_default, dict_default, bitwise_operator,
                           has_numbers, fill_missing, fill_missing_series)
from scipy import stats
from patsy import dmatrix
import re
from collections import OrderedDict


def mode(x):
    """Return the most frequent occurance.  If two or more values are tied
    with the most occurances, then return the lowest value.

    :param x: A data vector.
    :type x: pandas Series
    :rtype: The the most frequent value in x.
    """

    vc = x.value_counts()
    if len(vc) > 0:
        index_names = vc.index.names
        vc = vc.rename_axis('index').reset_index(name='counts')
        # sort to keep consistent output
        vc = vc.sort_values(['counts', 'index'], ascending=[False, True])
        vc = vc.set_index(['index'])
        vc.index.names = index_names
        return vc.index[0]
    else:
        return None


class BaseTransformer(TransformerMixin, BaseEstimator):
    """Base class for the transformers in this module.  Subclasses that learn
    from the data in ``fit`` set ``_fitted_attribute`` to the name of the
    attribute where the result is kept, so that scikit-learn can tell if they
    have been fitted.
    """

    _fitted_attribute = None

    def __sklearn_is_fitted__(self):
        """Used by scikit-learn to check if a ``Pipeline`` has been fitted.

        :rtype: boolean
        """
        return (self._fitted_attribute is None
                or hasattr(self, self._fitted_attribute))


class GroupByImputer(BaseTransformer):
    """Imputes Missing Values by Group with specified function. If a ``group``
    parameter is given, it can be the name of any function which can be passed
    to the ``agg`` function of a pandas ``GroupBy`` object.  If a ``group``
    paramter is not given, then only 'mean', 'median', and 'most_frequent'
    can be used.


    :param impute_type:
        The type of imputation to be performed.
    :type impute_type: string
    :param group:
        The column name or a list of column names to group the ``pandas
        DataFrame``.
    :type group: string or list of strings
    """

    _fitted_attribute = 'mapper'
    # functions that are only applied to columns with numeric dtypes
    _numeric_types = ['mean', 'median', 'sum', 'prod', 'std', 'var', 'sem']

    def __init__(self, impute_type, group=None):
        self.group = group
        self.impute_type = impute_type

    def fit(self, X, y=None):
        """Fit the imputer on X

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        if self.impute_type == 'most_frequent':
            impute_type = mode
        else:
            impute_type = self.impute_type

        if self.group:
            self.mapper = self._get_group_mapper(X, impute_type)
        elif impute_type == mode:
            self.mapper = X.mode().iloc[0, :].to_dict()
        elif impute_type in ['median', 'mean']:
            self.mapper = {}
            for col in X.columns:
                if has_numbers(X[col]):
                    series = X[col]
                    if series.dtype in ['object', 'bool']:
                        series = series.astype('float64')
                    self.mapper[col] = series.agg(impute_type)
        else:
            raise ValueError(("Can only use 'most_frequent', 'median',"
                              "or 'mean' impute_types without 'group'"
                              "specified."))
        return self

    def _get_group_mapper(self, X, impute_type):
        """get the value to impute for each column and group.  Columns that
        can't be used with the ``impute_type`` are left out.

        :param X: The input data.
        :type X: pandas DataFrame
        :param impute_type: The function to apply to each group.
        :type impute_type: string or callable
        :rtype: A dictionary mapping columns to dictionaries that map groups to
                values.
        """
        group = self.group if isinstance(self.group, list) else [self.group]
        cols = [col for col in X.columns if col not in group]
        if impute_type in self._numeric_types:
            cols = [col for col in cols
                    if pd.api.types.is_numeric_dtype(X[col])]
        elif impute_type in ['min', 'max']:
            # text with missing values couldn't be compared before pandas 3
            cols = [col for col in cols
                    if str(X[col].dtype) != 'str' or X[col].notnull().all()]

        groups = X.groupby(self.group, observed=True)
        mapper = {}
        for col in cols:
            try:
                mapper[col] = groups[col].agg(impute_type).to_dict()
            except TypeError:
                # the function doesn't work with this type of data
                continue
        return mapper

    def _get_value_from_map(self, x, col):
        """get a value from the mapper, for a given column and a ``pandas
        Series`` representing a row of data.

        :param x: A row of data from a ``DataFrame``.
        :type x: pandas Series
        :param col: The name of the column to impute a missing value.
        :type col: string
        :rtype:
            The value from self.mapper dictionary if exists, np.nan otherwise.
        """
        try:
            key = x[self.group]
            if isinstance(key, pd.Series):
                # groups aren't tuples when there is only one column
                key = tuple(key) if len(key) > 1 else key.iloc[0]
            return self.mapper[col][key]
        except KeyError:
            return np.nan

    def transform(self, X):
        """Impute the eligible missing values in X

        :param X: The input data with missing values to be imputed.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with eligible missing values imputed.
        """
        X = X.copy()
        if self.group:
            for col in self.mapper.keys():
                X[col] = fill_missing_series(X[col], X.apply(
                    lambda x: self._get_value_from_map(x, col), axis=1))
        else:
            X = fill_missing(X, self.mapper)
        return X


class MissingValueFiller(BaseTransformer):
    """Fill missing values with a specified value.  Should only be used with
    columns of similar dtypes.

    :param value: The value to impute for missing factors.
    """

    def __init__(self, value):
        self.value = value

    def fit(self, X, y=None):
        """Fit the imputer on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        return self

    def transform(self, X):
        """Impute the eligible missing values in X.

        :param X: The input data with missing values to be filled.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with eligible missing values filled.
        """
        X = fill_missing(X, self.value)
        return X


class OverMissingThresholdDropper(BaseTransformer):
    """Drop columns with more missing data than a given threshold.

    :param threshold: Maximum portion of missing data that is acceptable.  Must
                      be within the interval [0,1]
    :type threshold: float
    """

    _fitted_attribute = 'cols_to_drop'

    def __init__(self, threshold):
        if threshold > 1 or threshold < 0:
            raise ValueError("threshold must be within [0,1]")
        else:
            self.threshold = threshold

    def fit(self, X, y=None):
        """Fit the dropper on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        length = len(X)
        na_counts = X.isnull().sum()
        self.cols_to_drop = na_counts[
            (na_counts > int(length*(self.threshold)))].index.tolist()
        return self

    def transform(self, X):
        """Impute the eligible missing values in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with columns dropped.
        """
        X = X.drop(self.cols_to_drop, axis=1)
        return X


class ValueReplacer(BaseTransformer):
    """Replaces Values in each column according to a nested dictionary.
    ``inverse_mapper`` is probably more intuitive for when one value replaces
    many values.  Only one of ``inverse_mapper`` or ``mapper`` can be used.

    :param mapper: Nested dictionary with columns mapping to dictionaries
                   that map old values to new values.
    :type mapper: dictionary
    :param inverse_mapper: Nested dictionary with columns mapping to
                           dictionaries that map new values to a list of old
                           values
    :type inverse_mapper: dictionary

    ``mapper`` takes the form::

       {'column_name': {'old_value1': 'new_value1',
                        'old_value2': 'new_value1',
                        'old_value3': 'new_value2'}
        }

    while ``inverse_mapper`` takes the form::

       {'column_name': {'new_value1': ['old_value1', 'old_value2'],
                        'new_value2': ['old_value1']}
        }
    """

    def __init__(self, mapper=None, inverse_mapper=None):
        self.mapper = mapper
        self.inverse_mapper = inverse_mapper
        # check the parameters
        self._get_mapper()

    def _get_mapper(self):
        """get the mapper to use from either ``mapper`` or ``inverse_mapper``.

        :rtype: A dictionary mapping columns to dictionaries, which return the
                key for values that aren't replaced.
        """
        mapper = self.mapper
        if self.inverse_mapper and mapper:
            raise ValueError("Cannot use both a mapper and inverse_mapper.")
        elif self.inverse_mapper:
            mapper = {}
            for k, d in self.inverse_mapper.items():
                map2 = {}
                for key, value in d.items():
                    for string in value:
                        map2[string] = key
                mapper[k] = map2
        elif not mapper:
            raise ValueError("Must initialize with either mapper or "
                             "inverse_mapper.")
        return {key: dict_default(value) for key, value in mapper.items()}

    def fit(self, X, y=None):
        """Fit the value replacer on X.  Checks that all columns in mapper are
        in present in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        mapper = self._get_mapper()
        if len(set(mapper.keys()) - set(X.columns)) > 0:
            raise ValueError("Mapper contains columns not found in input"
                             "data: " +
                             ', '.join(set(mapper.keys())
                                       - set(X.columns)))
        return self

    def transform(self, X):
        """Replace the values in X with the values in the mapper.  Values not
        accounted for in the mapper will be left untransformed.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with old values mapped to new values.
        """
        X = X.copy(deep=True)
        for col, val in self._get_mapper().items():
            X[col] = X[col].map(val)
        return X


class FactorLimiter(BaseTransformer):
    """For each named column, it limits factors to a list of acceptable values.
    Non-comforming factors, including missing values, are replaced by a default
    value.

    :param factors_per_column: dictionary mapping column name keys to a
                               dictionary with a list of acceptable factor
                               values and a default factor value for
                               non-conforming values
    :type factors_per_column: dictionary

    ``factors_per_column`` takes the form::

       {'column_name': {'factors': ['value1', 'value2', 'value3'],
                        'default': 'value1'},
                        }
        }
    """

    def __init__(self, factors_per_column=None):
        self.factors_per_column = factors_per_column
        self.mapper = self._get_mapper()

    def _get_mapper(self):
        """get the mapper to use from ``factors_per_column``.

        :rtype: A dictionary mapping columns to dictionaries, which return the
                default for values that aren't in the list of factors.
        """
        if self.factors_per_column is None:
            raise ValueError("Must initialize with factors_per_column.")
        mapper = {}
        for col, specs in self.factors_per_column.items():
            # new_dict = dict_factory('new_dict', specs['default'])
            translation = {factor: factor for factor in specs['factors']}
            new_dict = dict_with_default(specs['default'], translation)
            # mapper[col] = new_dict(translation)
            mapper[col] = new_dict
        return mapper

    def fit(self, X, y=None):
        """Fit the factor limiter on X.  Checks that all columns in
        factors_per_column are in present in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        self.mapper = self._get_mapper()
        if len(set(self.mapper.keys()) - set(X.columns)) > 0:
            raise ValueError("factors_per_column contains keys not found in "
                             "DataFrame columns:" ', '.join(
                                 set(self.mapper.keys()) - set(X.columns)))
        return self

    def transform(self, X):
        """Limit the factors in X with the values in the factor_per_column.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with factors limited to the specifications.
        """
        X = X.copy(deep=True)
        for col, val in self.mapper.items():
            X[col] = X[col].map(val)
        return X


class SingleValueAboveThresholdDropper(BaseTransformer):
    """Removes columns with a single value representing a higher percentage
    of values than a given threshold

    :param threshold: percentage of single value in a column to be removed
    :type threshold: float
    :param dropna: If True, do not consider NaN as a value
    :type dropna: boolean
    """

    _fitted_attribute = 'cols_to_drop'

    def __init__(self, threshold=1, dropna=True):
        if threshold > 1 or threshold < 0:
            raise ValueError("threshold must be within [0,1]")
        else:
            self.threshold = threshold
        self.dropna = dropna

    def fit(self, X, y=None):
        """Fit the dropper on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        length = len(X)
        val_counts = X.apply(lambda x:
                             x.value_counts(dropna=self.dropna).iloc[0])
        self.cols_to_drop = val_counts[
            (val_counts >= int(length*(self.threshold)))].index.tolist()
        return self

    def transform(self, X):
        """Drop the columns in X with single values that exceed the threshold.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with columns dropped to the specifications.
        """
        X = X.drop(self.cols_to_drop, axis=1)
        return X


class SingleValueDropper(BaseTransformer):
    """Drop columns with only one unique value

    :param dropna: If True, do not consider NaN as a value
    :type dropna: boolean
    """

    _fitted_attribute = 'cols_to_drop'

    def __init__(self, dropna=True):
        self.dropna = dropna

    def _unique_values(self, x):
        values = x.unique().tolist()
        if self.dropna and x.isnull().sum() > 0:
            if None in values:
                values.remove(None)
            values = [value for value in values if value == value]
        return len(values)

    def fit(self, X, y=None):
        """Fit the dropper on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        val_counts = X.apply(self._unique_values, axis=0)
        self.cols_to_drop = val_counts[(val_counts <= 1)].index.tolist()
        return self

    def transform(self, X):
        """Drop the columns in X with single non-missing values.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with columns dropper.
        """
        X = X.drop(self.cols_to_drop, axis=1)
        return X


class ColumnExtractor(BaseTransformer):
    """Extract a list of columns from a ``DataFrame``.

    :param col: A list of columns to extract from the ``DataFrame``
    :type col: list of strings
    """
    def __init__(self, col):
        self.col = col

    def fit(self, X, y=None, **fit_params):
        """Fit the extractor on X. Checks that all columns are in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        if len(set(self.col) - set(X.columns)) > 0:
            raise ValueError("Column list contains columns not found in input"
                             "data: " +
                             ', '.join(set(self.col) - set(X.columns)))
        return self

    def transform(self, X, **transform_params):
        """Extract the specified columns in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with specified columns.
        """
        return pd.DataFrame(X[self.col])


class ColumnDropper(BaseTransformer):
    """Drop a list of columns from a ``DataFrame``.

    :param col: A list of columns to extract from the ``DataFrame``
    :type col: list of strings
    """
    def __init__(self, col):
        self.col = col

    def fit(self, X, y=None, **fit_params):
        """Fit the dropper on X. Checks that all columns are in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        if len(set(self.col) - set(X.columns)) > 0:
            raise ValueError("Column list contains columns not found in input "
                             "data: " + ', '.join(set(self.col)
                                                  - set(X.columns)))
        return self

    def transform(self, X, **transform_params):
        """Drop the specified columns in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` without specified columns.
        """
        return X.drop(self.col, axis=1)


class DummyCreator(BaseTransformer):
    """Create dummy variables from categorical variables.

    :param dummy_na: Add a column to indicate NaNs, if False NaNs are ignored.
    :type dummy_na: boolean
    :param drop_first: Whether to get k-1 dummies out of k categorical levels
                       by removing the first level.
    :type drop_first: boolean
    """

    _fitted_attribute = 'columns'

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def get_params(self, deep=True):
        """Get the parameters, which scikit-learn can't find on its own since
        they are given as ``kwargs``.

        :param deep: Not used, since no parameters are transformers.
        :type deep: boolean
        :rtype: A dictionary of parameter names and values.
        """
        return self.kwargs.copy()

    def set_params(self, **params):
        """Set parameters by name.

        :rtype: Returns self.
        """
        self.kwargs = {**self.kwargs, **params}
        return self

    def _get_dummies(self, X, fit):
        new_kwargs = self.kwargs.copy()
        if new_kwargs.get('dtype') is None:
            # the default changed to bool in pandas 2
            new_kwargs['dtype'] = np.uint8
        if not fit and 'drop_first' in self.kwargs:
            del new_kwargs['drop_first']
        return pd.get_dummies(X, **new_kwargs)

    def _fit(self, X):
        X = self._get_dummies(X, fit=True)
        self.columns = X.columns
        return X

    def fit(self, X, y=None, **fit_params):
        """Fit the dummy creator on X. Retains a record of columns produced
        with the fitting data.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        self._fit(X)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Fit the dummy creator on X, then transform X.  Same as calling
        self.fit().transform(), but more convenient and efficient.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        X = self._fit(X)
        return X

    def transform(self, X, **transform_params):
        """Create dummies for the columns in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with dummy variables.
        """
        X = self._get_dummies(X, fit=False)
        column_set = set(self.columns)
        data_column_set = set(X.columns)
        if column_set != data_column_set:
            # use same column order
            for col in self.columns:
                if col not in data_column_set:
                    X[col] = 0
        X = X[self.columns]
        return X


class ColumnValidator(BaseTransformer):
    """Ensure that the transformed dataset has the same columns and order as
    the original fit dataset. Could be useful to check at the beginning and
    end of pipelines.

    """

    _fitted_attribute = 'columns'

    def fit(self, X, y=None, **fit_params):
        """Fit the validator on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        self.columns = X.columns
        return self

    def transform(self, X, **transform_params):
        """Checks whether a dataset to transform has the same columns as the
        fitting dataset, and returns X with columns in the same order as the
        dataset in fit.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with specified columns.
        """
        if len(set(self.columns) - set(X.columns)) > 0:
            raise ValueError("New data is missing columns from original data: "
                             + ', '.join(set(self.columns) - set(X.columns)))
        elif len(set(X.columns) - set(self.columns)) > 0:
            raise ValueError("New data has columns not in the original data: "
                             + ', '.join(set(X.columns) - set(self.columns)))
        return pd.DataFrame(X[self.columns], index=X.index)


class TextContainsDummyExtractor(BaseTransformer):
    """Extract one or more dummy variables based on whether one or more text
    columns contains one or more strings.

    :param mapper: a mapping of new columns to criteria to populate it as True
    :type mapper: dict

    ``mapper`` takes the form::

      {'old_column1':
       {'new_column1':
        [{'pattern': 'string1', 'kwargs': {'case': False}},
         {'pattern': 'string2', 'kwargs': {'case': False}}
         ],
        'new_column2':
        [{'pattern': 'string3', 'kwargs': {'case': False}},
         {'pattern': 'string4', 'kwargs': {'case': False}}
         ],
        },
       'old_column2':
       {'new_column3':
        [{'pattern': 'string5', 'kwargs': {'case': False}},
         {'pattern': 'string6', 'kwargs': {'case': False}}
         ],
        'new_column4':
        [{'pattern': 'string7', 'kwargs': {'case': False}},
         {'pattern': 'string8', 'kwargs': {'case': False}}
         ]
        }
       }
    """

    def __init__(self, mapper):
        self.mapper = mapper

    def fit(self, X, y=None):
        """Fit the imputer on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        if len(set(self.mapper.keys()) - set(X.columns)) > 0:
            raise ValueError("Mapper contains columns not found in input"
                             "data: " +
                             ', '.join(set(self.mapper.keys())
                                       - set(X.columns)))
        return self

    def transform(self, X):
        """Impute the eligible missing values in X.

        :param X: The input data with missing values to be filled.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with eligible missing values filled.
        """
        X = X.copy(deep=True)
        for old_col, val in self.mapper.items():
            for new_col, terms in val.items():
                series_list = []
                for term in terms:
                    # missing text doesn't contain the pattern
                    kwargs = {'na': False, **term['kwargs']}
                    series_list.append(
                        X[old_col].str.contains(term['pattern'], **kwargs)
                    )
                X[new_col] = bitwise_operator(
                    pd.DataFrame(series_list).transpose(), 'or').astype(int)
        return X


class BitwiseOperator(BaseTransformer):
    """Apply a bitwise operator ``&`` or ``|`` to a list of columns.

    :param mapper: A mapping from new columns which will be defined by applying
                   the bitwise operator to a list of old columns
    :type mapper: dict
    :param operator: the name of the bitwise operator to apply.
                     'and', 'or' are acceptable inputs
    :type operator: str

    ``mapper`` takes the form::

      {'new_column1': ['old_column1', 'old_column2', 'old_column3'],
       'new_column2': ['old_column2', 'old_column4', 'old_column5']
       }

    """

    def __init__(self, operator, mapper):
        self.mapper = mapper
        if operator in ['and', 'or']:
            self.operator = operator
        else:
            raise ValueError("parameter operator can only be 'and' or 'or'")

    def fit(self, X, y=None, **fit_params):
        """Fit the dropper on X. Checks that all columns are in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        columns = [item for sublist in
                   [val for val in self.mapper.values()] for item in sublist]
        if len(set(columns) - set(X.columns)) > 0:
            raise ValueError("Column list contains columns not found in input "
                             "data:" + ', '.join(set(columns)
                                                 - set(X.columns)))
        return self

    def transform(self, X, **transform_params):
        """Drop the specified columns in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` without specified columns.
        """
        X = X.copy(deep=True)
        for new_col, cols in self.mapper.items():
            X[new_col] = bitwise_operator(X[cols], self.operator).astype(int)
        return X


class BoxCoxTransformer(BaseTransformer):
    """Create BoxCox Transformations on all columns.

    :param adder: the amount to add to each column before the BoxCox
                  transformation
    :type adder: numeric
    """

    _fitted_attribute = 'lambdas'

    def __init__(self, adder=0):
        self.adder = adder

    def fit(self, X, y=None, **fit_params):
        """Fit the transformer on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        self.columns = X.columns
        self.lambdas = dict()
        for col in self.columns:
            self.lambdas[col] = stats.boxcox(X[col] + self.adder)[1]
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Fit the validator on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        X = X.copy()
        self.columns = X.columns
        self.lambdas = dict()
        for col in self.columns:
            X[col], self.lambdas[col] = stats.boxcox(X[col] + self.adder)
        return X

    def transform(self, X, **transform_params):
        """Checks whether a dataset to transform has the same columns as the
        fitting dataset, and returns X with columns in the same order as the
        dataset in fit.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with specified columns.
        """
        X = X.copy()
        for col in self.lambdas:
            X[col] = stats.boxcox(X[col] + self.adder, self.lambdas[col])
        return X


class InteractionCreator(BaseTransformer):
    """Creates interactions across columns of a ``DataFrame``

    :param columns1: first list of columns to create interactions with each of
                     the second list of columns
    :type columns1: list of strings
    :param columns2: second list of columns to create interactions with each of
                     the second list of columns
    :type columns2: list of strings
    """

    _fitted_attribute = 'formula'

    def __init__(self, columns1, columns2):
        self.columns1 = columns1
        self.columns2 = columns2

    def fit(self, X, y=None, **fit_params):
        """Fit the transformer on X. Checks that all columns are in X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        if len((set(self.columns1) | set(self.columns2)) - set(X.columns)) > 0:
            raise ValueError("Column lists contains columns not found in input"
                             " data: " + ', '.join((set(self.columns1)
                                                    | set(self.columns2))
                                                   - set(X.columns)))
        formula = '0'
        for col1 in self.columns1:
            for col2 in self.columns2:
                formula = formula + '+' + col1 + ':' + col2
        self.formula = formula
        return self

    def transform(self, X, **transform_params):
        """Add specified interactions to X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` without specified columns.
        """

        model_matrix = dmatrix(self.formula, data=X, return_type='dataframe')
        return pd.concat([X, model_matrix], axis=1)


class StandardScaler(ScikitStandardScaler):
    """Standardize features by removing mean and scaling to unit variance

    :param columns: The columns to standardize. All columns are used if None.
    :type columns: list of strings
    :param copy: See the scikit-learn ``StandardScaler``.
    :type copy: boolean
    :param with_mean: If True, center the data before scaling.
    :type with_mean: boolean
    :param with_std: If True, scale the data to unit variance.
    :type with_std: boolean
    """

    def __init__(self, columns=None, *, copy=True, with_mean=True,
                 with_std=True):
        self.columns = columns
        super().__init__(copy=copy, with_mean=with_mean, with_std=with_std)

    def fit(self, X, y=None,  **fit_params):
        """Fit the transformer on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        # assign columns if not defined at init
        if self.columns is None:
            self.columns = X.columns

        super().fit(X[self.columns])
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Fit and transform the StandardScaler on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        X = X.copy()
        # assign columns if not defined at init
        if self.columns is None:
            self.columns = X.columns

        super().fit(X[self.columns])

        # transform proper columns
        X_transform = super().transform(X[self.columns])
        X_transform = pd.DataFrame(
            X_transform, columns=self.columns, index=X.index
        )

        # keep track of order and combine transform/non-transform columns
        cols_to_return = X.columns
        non_transformed_cols = [
            col for col in cols_to_return if col not in X_transform.columns
        ]
        X = pd.concat([X_transform, X[non_transformed_cols]], axis=1)

        # put columns back into original order
        X = X[cols_to_return]

        return X

    def transform(self, X, partial_cols=None, **transform_params):
        """Transform X with the standard scaling

        :param X: The input data.
        :type X: pandas DataFrame
        :param partial_cols: when specified, only return these columns
        :type X: list
        :rtype: A ``DataFrame`` with specified columns.
        """
        X = X.copy()
        # insert dummy columns into df if not provided
        if partial_cols is not None:
            for col in self.columns:  # ty: ignore[not-iterable]
                if col not in X.columns:
                    X[col] = 0

        # remember order of original df
        cols_to_return = X.columns

        # transform columns in self.columns
        X_transform = super().transform(X[self.columns])
        X_transform = pd.DataFrame(
            X_transform, columns=self.columns, index=X.index
        )

        # add columns that weren't defined to be transformed back in
        non_transformed_cols = [
            col for col in cols_to_return if col not in X_transform.columns
        ]
        X = pd.concat([X_transform, X[non_transformed_cols]], axis=1)

        # put columns back into original order
        X = X[cols_to_return]

        # return only specified columns
        if partial_cols is not None:
            X = X[partial_cols]

        return X

    def inverse_transform(self, X, partial_cols=None, **transform_params):
        """Inverse transform X with the standard scaling

        :param X: The input data.
        :type X: pandas DataFrame
        :param partial_cols: when specified, only return these columns
        :type X: list
        :rtype: A ``DataFrame`` with specified columns.
        """
        X = X.copy()
        # insert dummy columns into df if not provided
        if partial_cols is not None:
            for col in self.columns:  # ty: ignore[not-iterable]
                if col not in X.columns:
                    X[col] = 0

        # remember order of original df
        cols_to_return = X.columns

        # transform columns in self.columns
        X_transform = super().inverse_transform(
            X[self.columns]
        )
        X_transform = pd.DataFrame(
            X_transform, columns=self.columns, index=X.index
        )

        # add columns that weren't defined to be transformed back in
        non_transformed_cols = [
            col for col in cols_to_return if col not in X_transform.columns
        ]
        X = pd.concat([X_transform, X[non_transformed_cols]], axis=1)

        # put columns back into original order
        X = X[cols_to_return]

        # return only specified columns
        if partial_cols is not None:
            X = X[partial_cols]

        return X


class ColumnNameCleaner(BaseTransformer):
    """Replaces spaces and formula symbols in column names that conflict with
    patsy formula interpretation
    """

    _fitted_attribute = 'columns'

    def fit(self, X, y=None, **fit_params):
        """Fit the transformer on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        matcher = re.compile(r'[^A-Z0-9_]', flags=re.IGNORECASE)
        self.columns = (X.columns
                        .str.strip()
                        .str.replace('+', '_and_', regex=False)
                        .str.replace('*', '_by_', regex=False)
                        .str.replace('/', '_or_', regex=False)
                        .str.replace(matcher, '_', regex=True))
        return self

    def transform(self, X, **transform_params):
        """Transform X with clean column names for patsy

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with specified columns.
        """
        # ensure that columns are in same order as in fit
        X = X.copy()
        X.columns = self.columns
        return X


class PolynomialFeatures(BaseTransformer):
    """Creates polynomail features from inputs.

    :param degree: The degree of the polynomial
    :interaction_only: if true, only interaction features are produced:
    features that are products of at most degree distinct input features.
    """

    _fitted_attribute = 'name_dict'

    def __init__(self, degree=2, interaction_only=False):
        self.degree = degree
        self.interaction_only = interaction_only

    def fit(self, X, y=None, **fit_params):
        """Fit the transformer on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        self.columns = X.columns
        self.SkPolynomialFeatures = SkPolynomialFeatures(
            degree=self.degree,
            interaction_only=self.interaction_only,
            include_bias=False
        )
        self.SkPolynomialFeatures.fit(X.values)

        # get polynomial feature names
        self.poly_feat = [
            str(e) for e in self.SkPolynomialFeatures.get_feature_names_out()
            if 'x' in e
        ]

        # for each polynomial feature name (x0, x1, etc)
        # map to df column name
        self.name_dict = OrderedDict()
        for n in np.arange(0, len(self.columns)):
            self.name_dict[self.poly_feat[n]] = [self.columns[n]]

        # reverse OrderedDict to avoid name issues
        # eg., x1 & x11 confusion in column_name_string.replace()
        self.name_dict = OrderedDict(reversed(list(self.name_dict.items())))

        return self

    def transform(self, X, **transform_params):
        """Transform X with clean column names for patsy

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with specified columns.
        """
        X = X.copy()[self.columns]
        X_transform = self.SkPolynomialFeatures.transform(X.values)

        # replace poly_feat names (x0, x1, etc.)
        # with actual column names and cleanup
        new_cols = self.poly_feat.copy()
        for poly_feat in self.name_dict.keys():
            for i, col in enumerate(new_cols):
                new_cols[i] = (
                    new_cols[i]
                    .replace(' ', '*')
                    .replace(poly_feat, self.name_dict[poly_feat][0])
                )

        # return df with original names used
        X_transform = pd.DataFrame(
            X_transform,
            columns=new_cols,
            index=X.index
        )

        return X_transform


class ContinuousFeatureBinner(BaseTransformer):
    """Creates bins for continuous features

    :param field: the continuous field for which to create bins
    :type field: string

    :param bins: The criteria to bin by.
    :type bins: array-like

    :param right_inclusive: interval should be right-inclusive or not
    :type right_inclusive: bool
    """
    def __init__(self, field, bins, right_inclusive=True):
        self.field = field
        self.bins = bins
        self.right_inclusive = right_inclusive

    def fit(self, X, y=None):
        """Fit the ContinuousFeatureBinner on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        if self.field not in X.columns:
            raise ValueError('field not in X.')
        return self

    def transform(self, X):
        """Transform X on ``field``, adding a new column with ``_GRP``
        appended.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with specified columns.
        """
        X = X.copy(deep=True)
        if self.field not in X.columns:
            raise ValueError('Field not found in dataframe.')

        # use pandas.cut() to create bins
        X[str(self.field) + str('_GRP')] = pd.cut(
            x=X[self.field],
            bins=self.bins,
            right=self.right_inclusive
        )

        # keep labels like (0, 3], which pandas 3 converts to (0.0, 3.0] if
        # any values aren't in a bin
        X[str(self.field) + str('_GRP')] = (
            X[str(self.field) + str('_GRP')].cat.rename_categories(str)
        )

        # return labels as strings
        X[str(self.field) + str('_GRP')] = (
            X[str(self.field) + str('_GRP')].astype('str')
        )

        # label everything not in a bin as 'Other'
        X[str(self.field) + str('_GRP')] = (
            X[str(self.field) + str('_GRP')]
            .replace('nan', np.nan)
            .fillna(value='Other')
        )

        return X


class TypeExtractor(BaseTransformer):
    """Returns dataframe with only specified field type

    :param type: desired type; either 'numeric' or 'categorical'
    :type type: string
    """

    _fitted_attribute = 'selected_fields'


    def __init__(self, type):
        self.type = type

    def fit(self, df, y=None, **fit_params):
        """Fit the TypeExtractor on X.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        if self.type == 'numeric':
            df = df.select_dtypes(include=[np.number])
            self.selected_fields = list(df.columns)

        elif self.type == 'categorical':
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            cat_cols = [col for col in df.columns if col not in numeric_cols]
            df = df[cat_cols]
            self.selected_fields = cat_cols

        return self

    def transform(self, df, **transform_params):
        """Extract all columns of ``type``.

        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with extracted columns.
        """
        df = df[self.selected_fields]
        return df


class GenericTransformer(BaseTransformer):
    """Generic transformer that applies user-defined function within
    pipeline framework. Arbitrary callable should only make transformations
    and does not store any fit() parameters. Lambda functions are not supported
    as they cannot be pickled.

    :param function: arbitrary function to use as a transformer
    :type function: callable
    :param params: dict with function parameter name as key and parameter value
                   as value
    :type params: dict
    """
    def __init__(self, function, params=None):
        self.function = function
        self.params = params

    def transform(self, X, **transform_params):
        if self.params is None:
            X_transform = self.function(X)
        else:
            X_transform = self.function(X, **self.params)

        return X_transform

    def fit(self, X, y=None, **fit_params):
        return self


class MissingColumnsReplacer(BaseTransformer):
    """Fill in missing columns to a DataFrame
    :param cols: The expected list of columns.
    :param value: The value to fill the new columns with by default
    """
    def __init__(self, cols, value):
        self.cols = cols
        self.value = value

    def fit(self, X, y=None):
        """Fit the imputer on X.
        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        return self

    def transform(self, X):
        """Impute the eligible missing values in X.
        :param X: The input data with missing values to be filled.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` with eligible missing values filled.
        """
        X = X.copy(deep=True)
        new_cols = sorted(list(set(self.cols) - set(X.columns)))
        for col in new_cols:
            X[col] = np.nan
        if new_cols:
            X[new_cols] = fill_missing(X[new_cols], self.value)
        return X


class SklearnPandasWrapper(BaseTransformer):
    """Wrap a scikit-learn Transformer with a pandas-friendly version that
    keeps columns and row indices in place.  Will only work for Transformers
    that do not add or change the order of columns.
    :param transformer: The scikit-learn compatible Transformer object.
    :type transformer: sklearn Transformer
    """

    _fitted_attribute = 'columns'

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None):
        """Fit the imputer on X.
        :param X: The input data.
        :type X: pandas DataFrame
        :rtype: Returns self.
        """
        self.columns = X.columns
        self.transformer.fit(X, y)
        return self

    def transform(self, X):
        """Transform values in X.
        :param X: The input data to be transformed.
        :type X: pandas DataFrame
        :rtype: A ``DataFrame`` trasnformed.
        """
        X_new = self.transformer.transform(X)
        X_df = pd.DataFrame(X_new)
        X_df.columns = self.columns
        X_df.index = X.index
        return X_df
