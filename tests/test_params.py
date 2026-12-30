#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
test_params
----------------------------------

Tests that parameters work with the scikit-learn functions that copy and change
transformers, such as `clone` and `GridSearchCV`.
"""

import pytest
from sktutor.preprocessing import (GroupByImputer, ValueReplacer,
                                   FactorLimiter, DummyCreator, StandardScaler,
                                   PolynomialFeatures)
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
import pandas as pd
import pandas.testing as tm
from tests.test_pipeline import (FITTED_TRANSFORMERS, OTHER_TRANSFORMERS,
                                 get_name)


class TestClone(object):

    @pytest.mark.parametrize(
        'prep', FITTED_TRANSFORMERS + OTHER_TRANSFORMERS, ids=get_name)
    def test_same_result(self, prep, full_data_numeric):
        # Test that a clone of each transformer gives the same result
        if get_name(prep) == 'TextContainsDummyExtractor':
            full_data_numeric['text'] = 'x'
        result = clone(prep).fit_transform(full_data_numeric)
        expected = prep.fit_transform(full_data_numeric)
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize('prep, params', [
        (GroupByImputer('most_frequent', 'b'),
         {'impute_type': 'most_frequent', 'group': 'b'}),
        (ValueReplacer({'c': {'a': 'z'}}),
         {'mapper': {'c': {'a': 'z'}}, 'inverse_mapper': None}),
        (ValueReplacer(inverse_mapper={'c': {'z': ['a']}}),
         {'mapper': None, 'inverse_mapper': {'c': {'z': ['a']}}}),
        (DummyCreator(drop_first=True, dummy_na=True),
         {'drop_first': True, 'dummy_na': True}),
        (StandardScaler(['a'], with_mean=False, with_std=False, copy=False),
         {'columns': ['a'], 'with_mean': False, 'with_std': False,
          'copy': False})
    ])
    def test_keep_params(self, prep, params):
        # Test that a clone keeps every parameter
        assert clone(prep).get_params() == params

    def test_repr(self):
        # Test that parameters are shown
        prep = DummyCreator(drop_first=True)
        assert repr(prep) == 'DummyCreator(drop_first=True)'

    def test_dummy_creator(self, full_data_factors):
        # Test that a clone of DummyCreator still drops the first level
        prep = clone(DummyCreator(drop_first=True))
        result = prep.fit_transform(full_data_factors[['c']])
        assert result.columns.tolist() == ['c_b', 'c_c']

    def test_standard_scaler(self, full_data_numeric):
        # Test that a clone of StandardScaler still doesn't center or scale
        prep = clone(StandardScaler(with_mean=False, with_std=False))
        result = prep.fit_transform(full_data_numeric)
        tm.assert_frame_equal(result, full_data_numeric, check_dtype=False)

    def test_inverse_mapper(self, full_data_factors):
        # Test that a clone of ValueReplacer still uses inverse_mapper
        prep = clone(ValueReplacer(inverse_mapper={'c': {'z': ['a', 'b']}}))
        result = prep.fit_transform(full_data_factors)['c'].tolist()
        expected = ['z', 'z', 'z', 'z', 'z', 'c', 'c', 'z', 'z', 'c']
        assert result == expected


class TestSetParams(object):

    def test_group_by_imputer(self, missing_data):
        # Test changing to and from most_frequent
        prep = GroupByImputer('mean', 'b')
        prep.set_params(impute_type='most_frequent')
        result = prep.fit_transform(missing_data)
        expected = GroupByImputer('most_frequent', 'b').fit_transform(
            missing_data)
        tm.assert_frame_equal(result, expected)

    def test_value_replacer(self, full_data_factors):
        # Test changing the mapper
        prep = ValueReplacer({'c': {'a': 'z'}})
        prep.set_params(mapper={'c': {'a': 'y'}})
        result = prep.fit_transform(full_data_factors)
        expected = ValueReplacer({'c': {'a': 'y'}}).fit_transform(
            full_data_factors)
        tm.assert_frame_equal(result, expected)

    def test_value_replacer_2_mappers_error(self, full_data_factors):
        # Test throwing error when a second mapper is added
        prep = ValueReplacer({'c': {'a': 'z'}})
        prep.set_params(inverse_mapper={'c': {'z': ['a']}})
        with pytest.raises(ValueError):
            prep.fit(full_data_factors)

    def test_factor_limiter(self, full_data_factors):
        # Test changing the factors
        factors = {'c': {'factors': ['a'], 'default': 'b'}}
        prep = FactorLimiter({'c': {'factors': ['a'], 'default': 'z'}})
        prep.set_params(factors_per_column=factors)
        result = prep.fit_transform(full_data_factors)
        expected = FactorLimiter(factors).fit_transform(full_data_factors)
        tm.assert_frame_equal(result, expected)

    def test_factor_limiter_no_factors_error(self):
        # Test throwing error without any factors
        with pytest.raises(ValueError):
            FactorLimiter()

    def test_dummy_creator(self, full_data_factors):
        # Test that other parameters are kept
        prep = DummyCreator(drop_first=True)
        prep.set_params(prefix_sep='-')
        result = prep.fit_transform(full_data_factors[['c']])
        assert result.columns.tolist() == ['c-b', 'c-c']

    def test_polynomial_features(self):
        # Test changing the degree
        prep = PolynomialFeatures(degree=2)
        prep.set_params(degree=3)
        result = prep.fit_transform(pd.DataFrame({'a': [1, 2]}))
        assert result.columns.tolist() == ['a', 'a^2', 'a^3']


class TestGridSearch(object):

    def test_grid_search(self, full_data_numeric):
        # Test that parameters are used when searching for the best ones
        X = full_data_numeric[['e']]
        # only a degree of 3 can fit this
        y = X['e'] ** 3
        pipeline = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=1),
            Ridge(alpha=1e-8)
        )
        param_grid = {'polynomialfeatures__degree': [1, 2, 3],
                      'standardscaler__with_mean': [True, False]}
        search = GridSearchCV(pipeline, param_grid, cv=5,
                              scoring='neg_mean_squared_error')
        search.fit(X, y)
        assert search.best_params_['polynomialfeatures__degree'] == 3
        assert search.best_score_ == pytest.approx(0, abs=1e-3)

    def test_dummy_creator_params(self, full_data_factors):
        # Test searching over parameters given as kwargs
        pipeline = make_pipeline(
            DummyCreator(columns=['c', 'd'], drop_first=False), Ridge())
        param_grid = {'dummycreator__drop_first': [True, False]}
        search = GridSearchCV(pipeline, param_grid, cv=2)
        search.fit(full_data_factors, range(len(full_data_factors)))
        scores = search.cv_results_['mean_test_score']
        assert scores[0] != scores[1]
