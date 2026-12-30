#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
test_dtypes
----------------------------------

Tests that the dtypes returned by the `preprocessing` module stay the same
across versions of pandas and scikit-learn.
"""

import pytest
from sktutor.preprocessing import (GroupByImputer, MissingValueFiller,
                                   ValueReplacer, FactorLimiter, DummyCreator,
                                   TextContainsDummyExtractor,
                                   BitwiseOperator, InteractionCreator,
                                   StandardScaler, PolynomialFeatures,
                                   ContinuousFeatureBinner, TypeExtractor,
                                   MissingColumnsReplacer)
import pandas as pd
import pandas.testing as tm


@pytest.mark.usefixtures("mixed_type_data")
class TestGroupByImputerDtypes(object):

    def test_all_mean(self, mixed_type_data):
        # Test that numbers in object columns are imputed with the mean
        prep = GroupByImputer('mean')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 3.0, 3.0, 5.0]
        expected['object_int'] = [1.0, 8 / 3, 3.0, 4.0]
        expected['object_bool'] = pd.Series([True, 2 / 3, False, True],
                                            dtype='object')
        tm.assert_frame_equal(result, expected)

    def test_all_median(self, mixed_type_data):
        # Test that numbers in object columns are imputed with the median
        prep = GroupByImputer('median')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 3.0, 3.0, 5.0]
        expected['object_int'] = [1.0, 3.0, 3.0, 4.0]
        expected['object_bool'] = pd.Series([True, 1.0, False, True],
                                            dtype='object')
        tm.assert_frame_equal(result, expected)

    def test_all_most_frequent(self, mixed_type_data):
        # Test that every column is imputed with the most frequent value
        prep = GroupByImputer('most_frequent')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 1.0, 3.0, 5.0]
        expected['object_int'] = [1, 1, 3, 4]
        expected['text'] = ['a', 'b', 'b', 'b']
        expected['object_bool'] = [True, True, False, True]
        expected.loc[1, 'date'] = expected.loc[0, 'date']
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize('impute_type', ['mean', 'median'])
    def test_all_digits_in_text(self, impute_type):
        # Test that text isn't imputed with a number
        X = pd.DataFrame({'a': ['1', '2', None, '4']})
        prep = GroupByImputer(impute_type)
        result = prep.fit_transform(X)
        tm.assert_frame_equal(result, X)

    def test_groups_duplicate_index(self, mixed_type_data):
        # Test that rows with the same index are imputed separately
        mixed_type_data.index = [0, 1, 1, 0]
        mixed_type_data['float'] = [1.0, None, None, 5.0]
        mixed_type_data = mixed_type_data[['group', 'float']]
        prep = GroupByImputer('mean', 'group')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 1.0, 5.0, 5.0]
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize('impute_type', ['mean', 'median', 'sum'])
    def test_groups_numeric(self, mixed_type_data, impute_type):
        # Test that only numeric dtypes are imputed for numeric functions
        prep = GroupByImputer(impute_type, 'group')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 1.0, 3.0, 5.0]
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize('impute_type', ['min', 'max'])
    def test_groups_min_max(self, mixed_type_data, impute_type):
        # Test that all columns except for text are imputed
        prep = GroupByImputer(impute_type, 'group')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 1.0, 3.0, 5.0]
        expected['object_int'] = [1, 1, 3, 4]
        expected['object_bool'] = [True, True, False, True]
        expected.loc[1, 'date'] = expected.loc[0, 'date']
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize('impute_type', ['most_frequent', 'first'])
    def test_groups_any_dtype(self, mixed_type_data, impute_type):
        # Test that every column is imputed
        prep = GroupByImputer(impute_type, 'group')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 1.0, 3.0, 5.0]
        expected['object_int'] = [1, 1, 3, 4]
        expected['text'] = ['a', 'a', 'b', 'b']
        expected['object_bool'] = [True, True, False, True]
        expected.loc[1, 'date'] = expected.loc[0, 'date']
        tm.assert_frame_equal(result, expected)

    def test_groups_callable(self, mixed_type_data):
        # Test that columns are skipped when the function can't be applied
        prep = GroupByImputer(lambda x: x.mean(), 'group')
        prep.fit(mixed_type_data[['group', 'float', 'text']])
        expected = {'float': {'x': 1.0, 'y': 4.0}}
        assert prep.mapper == expected

    def test_groups_categorical(self, mixed_type_data):
        # Test grouping by a categorical column with an unused category
        mixed_type_data = mixed_type_data[['group', 'float', 'text']]
        group = mixed_type_data['group'].astype('category')
        mixed_type_data = mixed_type_data.assign(
            group=group.cat.add_categories('z'))
        prep = GroupByImputer('most_frequent', 'group')
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 1.0, 3.0, 5.0]
        expected['text'] = ['a', 'a', 'b', 'b']
        tm.assert_frame_equal(result, expected)


@pytest.mark.usefixtures("mixed_type_data")
class TestMissingValueFillerDtypes(object):

    def test_fill_number(self, mixed_type_data):
        # Test filling numeric columns, including object columns
        prep = MissingValueFiller(0)
        result = prep.fit_transform(mixed_type_data[['float', 'object_int']])
        exp_dict = {'float': [1.0, 0.0, 3.0, 5.0],
                    'object_int': [1, 0, 3, 4]
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_fill_number_in_text(self, mixed_type_data):
        # Test filling a text column with a number
        prep = MissingValueFiller(0)
        result = prep.fit_transform(mixed_type_data[['text']])
        expected = pd.DataFrame({'text': ['a', 0, 'b', 'b']})
        tm.assert_frame_equal(result, expected)

    def test_fill_text_in_number(self, mixed_type_data):
        # Test filling a numeric column with text
        prep = MissingValueFiller('Missing')
        result = prep.fit_transform(mixed_type_data[['float']])
        expected = pd.DataFrame({'float': [1.0, 'Missing', 3.0, 5.0]})
        tm.assert_frame_equal(result, expected)

    def test_fill_dict(self, mixed_type_data):
        # Test filling with a different value for each column
        prep = MissingValueFiller({'float': 0, 'text': 'Missing'})
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['float'] = [1.0, 0.0, 3.0, 5.0]
        expected['text'] = ['a', 'Missing', 'b', 'b']
        tm.assert_frame_equal(result, expected)


@pytest.mark.usefixtures("mixed_type_data")
class TestReplacerDtypes(object):

    def test_value_replacer(self, mixed_type_data):
        # Test that missing values and other columns are left alone
        mapper = {'text': {'a': 'z'}, 'int': {1: 9}}
        prep = ValueReplacer(mapper)
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['text'] = ['z', None, 'b', 'b']
        expected['int'] = [9, 2, 3, 4]
        tm.assert_frame_equal(result, expected)

    def test_factor_limiter(self, mixed_type_data):
        # Test that missing values are replaced with the default
        factors = {'text': {'factors': ['a'], 'default': 'other'}}
        prep = FactorLimiter(factors)
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['text'] = ['a', 'other', 'other', 'other']
        tm.assert_frame_equal(result, expected)


@pytest.mark.usefixtures("mixed_type_data")
class TestDummyDtypes(object):

    def test_default_dtype(self, mixed_type_data):
        # Test that dummies are uint8 by default
        prep = DummyCreator()
        result = prep.fit_transform(mixed_type_data[['int', 'text']])
        exp_dict = {'int': [1, 2, 3, 4],
                    'text_a': pd.Series([1, 0, 0, 0], dtype='uint8'),
                    'text_b': pd.Series([0, 0, 1, 1], dtype='uint8')
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_missing_level(self, mixed_type_data):
        # Test the dtype of a dummy for a level missing from new data
        mixed_type_data = mixed_type_data[['int', 'text']]
        prep = DummyCreator()
        prep.fit(mixed_type_data)
        result = prep.transform(mixed_type_data.iloc[:1])
        exp_dict = {'int': [1],
                    'text_a': pd.Series([1], dtype='uint8'),
                    'text_b': [0]
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_defined_dtype(self, mixed_type_data):
        # Test that a dtype can still be chosen
        prep = DummyCreator(dtype=float, drop_first=True)
        result = prep.fit_transform(mixed_type_data[['int', 'text']])
        exp_dict = {'int': [1, 2, 3, 4],
                    'text_b': [0.0, 0.0, 1.0, 1.0]
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_text_contains(self, mixed_type_data):
        # Test that missing text doesn't contain the patterns
        mapper = {'text': {'a_or_b': [{'pattern': 'A',
                                       'kwargs': {'case': False}},
                                      {'pattern': 'b', 'kwargs': {}}]}}
        prep = TextContainsDummyExtractor(mapper)
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['a_or_b'] = [1, 0, 1, 1]
        tm.assert_frame_equal(result, expected)

    def test_text_contains_one_pattern(self, mixed_type_data):
        # Test missing text with only one pattern
        mapper = {'text': {'has_a': [{'pattern': 'a', 'kwargs': {}}]}}
        prep = TextContainsDummyExtractor(mapper)
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['has_a'] = [1, 0, 0, 0]
        tm.assert_frame_equal(result, expected)

    def test_bitwise(self, boolean_data):
        # Test that bitwise operators return int64
        prep = BitwiseOperator('and', {'f': ['a', 'b']})
        result = prep.fit_transform(boolean_data)
        expected = boolean_data.copy()
        expected['f'] = [1, 0, 0, 0]
        tm.assert_frame_equal(result, expected)


@pytest.mark.usefixtures("mixed_type_data")
class TestNumericDtypes(object):

    def test_interactions_with_text(self, mixed_type_data):
        # Test interactions between numeric and text columns
        mixed_type_data = mixed_type_data[['int', 'group']]
        prep = InteractionCreator(['int'], ['group'])
        result = prep.fit_transform(mixed_type_data)
        expected = mixed_type_data.copy()
        expected['int:group[x]'] = [1.0, 2.0, 0.0, 0.0]
        expected['int:group[y]'] = [0.0, 0.0, 3.0, 4.0]
        tm.assert_frame_equal(result, expected)

    def test_standard_scaler(self, mixed_type_data):
        # Test that only the defined columns are changed
        prep = StandardScaler(columns=['bool'])
        result = prep.fit_transform(mixed_type_data[['int', 'bool']])
        exp_dict = {'int': [1, 2, 3, 4],
                    'bool': [3 ** -.5, -3 ** .5, 3 ** -.5, 3 ** -.5]
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_polynomial_features(self):
        # Test that polynomial features are floats
        prep = PolynomialFeatures(degree=2)
        result = prep.fit_transform(pd.DataFrame({'a': [1, 2], 'b': [3, 4]}))
        exp_dict = {'a': [1.0, 2.0],
                    'b': [3.0, 4.0],
                    'a^2': [1.0, 4.0],
                    'a*b': [3.0, 8.0],
                    'b^2': [9.0, 16.0]
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_binner_labels(self, mixed_type_data):
        # Test that bin labels are text
        prep = ContinuousFeatureBinner('float', [0, 2.5, 4])
        result = prep.fit_transform(mixed_type_data[['float']])
        exp_dict = {'float': [1.0, None, 3.0, 5.0],
                    'float_GRP': ['(0.0, 2.5]', 'Other', '(2.5, 4.0]',
                                  'Other']
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_binner_integer_labels(self, mixed_type_data):
        # Test that integer bins are kept in the labels
        prep = ContinuousFeatureBinner('float', [0, 2, 4],
                                       right_inclusive=False)
        result = prep.fit_transform(mixed_type_data[['float']])
        exp_dict = {'float': [1.0, None, 3.0, 5.0],
                    'float_GRP': ['[0, 2)', 'Other', '[2, 4)', 'Other']
                    }
        expected = pd.DataFrame(exp_dict)
        tm.assert_frame_equal(result, expected)

    def test_type_extractor(self, mixed_type_data):
        # Test that booleans aren't considered to be numeric
        prep = TypeExtractor('numeric')
        prep.fit(mixed_type_data)
        assert prep.selected_fields == ['float', 'int']
        prep = TypeExtractor('categorical')
        prep.fit(mixed_type_data)
        assert prep.selected_fields == ['group', 'object_int', 'text', 'bool',
                                        'object_bool', 'date']


class TestMissingColumnsReplacerDtypes(object):

    @pytest.mark.parametrize('value, new_values', [
        (0, [0.0, 0.0]),
        (1.5, [1.5, 1.5]),
        ('Missing', ['Missing', 'Missing']),
        (True, [True, True])
    ])
    def test_new_column(self, value, new_values):
        # Test the dtype of a new column for each type of value
        X = pd.DataFrame({'a': [1, 2]})
        prep = MissingColumnsReplacer(['a', 'b'], value)
        result = prep.fit_transform(X)
        expected = pd.DataFrame({'a': [1, 2], 'b': new_values})
        tm.assert_frame_equal(result, expected)
