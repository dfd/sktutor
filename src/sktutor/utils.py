# -*- coding: utf-8 -*-
from numbers import Number
import numpy as np
import pandas as pd


class dict_with_default(dict):
    """Dictionary that returns a default value when key is missing

    :param default: default value to return when key is missing
    """
    def __init__(self, default, *args, **kwargs):
        super(dict_with_default, self).__init__(*args, **kwargs)
        self.default = default

    def __missing__(self, key):
        return self.default


def dict_factory(name, default):
    """Return a subclass of dict with a default value

    :param name: name of the subclass
    :type name: string
    :param default: the default value returned by the dict instead of KeyError
    """
    def __missing__(self, key):
        return default
    new_class = type(name, (dict,), {"__missing__": __missing__})
    return new_class


class dict_default(dict):
    """Dictionary subclass that returns the key instead of a KeyError
    """
    def __missing__(self, key):
        return key


def bitwise_operator(frame, operator):
    """Returns the result of applying the bitwise ``|`` or ``&`` operator to a
    list of series

    :param frame: data with colums to apply the bitwise operator to
    :type frame: DataFrame
    :param operator: the operator to apply. 'and' and 'or' are acceptable
                     values
    """
    num_cols = frame.shape[1]
    if num_cols == 1:
        return frame.iloc[:, 0]
    else:
        series = frame.iloc[:, 0]
        for i in range(1, num_cols):
            if operator == 'and':
                series = series & frame.iloc[:, i]
            elif operator == 'or':
                series = series | frame.iloc[:, i]
    return series


def bitwise_xor(frame):
    """Returns the result of applying the bitwise ``^`` operator to two Series
    in a DataFrame

    :param frame: data with colums to apply the bitwise or operator to
    :type frame: DataFrame
    """
    num_cols = frame.shape[1]
    if num_cols != 2:
        raise ValueError("DataFrame must have 2 columns.")
    else:
        series = frame.iloc[:, 0] ^ frame.iloc[:, 1]
    return series


def bitwise_not(frame):
    """Returns the result of applying the bitwise ``~`` operator to the
    boolean conversion of the DataFrame

    :param frame: data with colums to apply the bitwise or operator to
    :type frame: DataFrame
    """
    return ~frame.astype('bool')


def has_numbers(series):
    """Returns whether a Series only has numbers or booleans, other than
    missing values.  They can be stored in an object column.

    :param series: the data to check
    :type series: pandas Series
    """
    if series.dtype == 'object':
        return pd.api.types.infer_dtype(series, skipna=True) in [
            'integer', 'floating', 'mixed-integer-float', 'decimal', 'boolean']
    return (pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_timedelta64_dtype(series))


def is_compatible(series, value):
    """Returns whether a value can be kept in a Series without changing the
    dtype to object.

    :param series: the data that the value will be added to
    :type series: pandas Series
    :param value: a single value, or a Series that came from the same data
    """
    if isinstance(value, pd.Series):
        return True
    elif str(series.dtype) == 'str':
        return isinstance(value, str)
    elif isinstance(series.dtype, np.dtype) and series.dtype.kind in 'iuf':
        return (isinstance(value, Number)
                and not isinstance(value, (bool, np.bool_)))
    return True


def fill_missing_series(series, value):
    """Returns a Series with missing values filled.  An object column is
    converted to a more specific dtype when possible, which pandas stopped
    doing in version 3.

    :param series: the data to fill
    :type series: pandas Series
    :param value: the value to fill with, or a Series of values with the same
                  index
    """
    missing = series.isnull()
    if isinstance(value, pd.Series):
        missing = missing & value.notnull()
    if not missing.any():
        return series

    if series.dtype == 'object' or not is_compatible(series, value):
        filled = series.astype('object')
        if isinstance(value, pd.Series):
            filled[missing] = value[missing].tolist()
        else:
            filled[missing] = value
    else:
        filled = series.fillna(value)

    if filled.dtype == 'object':
        inferred = filled.infer_objects()
        # leave text as an object if it started that way
        if not (series.dtype == 'object'
                and pd.api.types.infer_dtype(inferred) == 'string'):
            filled = inferred
    return filled


def fill_missing(X, value):
    """Returns a DataFrame with missing values filled, with the same dtypes for
    all versions of pandas.

    :param X: the data to fill
    :type X: pandas DataFrame
    :param value: the value to fill with, or a dictionary or Series with a
                  value for each column.  Columns without a value aren't filled
    """
    if not isinstance(X, pd.DataFrame) or isinstance(value, pd.DataFrame):
        return X.fillna(value)
    if X.shape[1] == 0:
        return X.copy()

    series_list = []
    for i, col in enumerate(X.columns):
        series = X.iloc[:, i]
        if isinstance(value, (dict, pd.Series)):
            if col in value and pd.notnull(value[col]):
                series = fill_missing_series(series, value[col])
        else:
            series = fill_missing_series(series, value)
        series_list.append(series)
    filled = pd.concat(series_list, axis=1)
    filled.columns = X.columns
    return filled
